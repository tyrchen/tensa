//! Universal 2D/3D Multimodal Rotary Position Embeddings (`mRoPE`) over [`tensa_core::Backend`].
//!
//! Covers all four Hugging Face VLM rotary conventions with a single zero-allocation BF16 GPU/CPU
//! kernel (`mrope_bf16`) using global NeoX half-split `(j, j + half_rot)` pairing and optional
//! partial-RoPE tail passthrough:
//! - [`MRoPeMode::Contiguous3d`]: Qwen2.5-VL 3D `[T, H, W]` contiguous sections (`mrope_section =
//!   [s_t, s_h, s_w]`, global frequency `theta^(-j / half_rot)`).
//! - [`MRoPeMode::Interleaved3d`]: Qwen3-VL / Qwen4 3D `[T, H, W]` interleaved sections
//!   (`recomposition_frequencies` `[T, H, W, T, H, W, ...]`, global frequency `theta^(-j /
//!   half_rot)`). Both 3D modes degenerate bit-for-bit to standard 1D NeoX RoPE on text tokens
//!   where `pos_t == pos_h == pos_w`.
//! - [`MRoPeMode::Vit2dLocalFreq`]: Qwen2.5-VL / Qwen3-VL / Qwen4 2D ViT spatial RoPE (`section =
//!   [0, d_h, d_w]`, per-axis local frequencies `theta^(-i / d_axis)` paired globally across `(j, j
//!   + half_rot)`).
//! - [`MRoPeMode::Vit2dPixtral`]: Pixtral-ViT 2D spatial RoPE (`section = [0, d_h, d_w]`, even
//!   global frequencies `2*i` for `H` and odd global frequencies `2*i + 1` for `W` paired globally
//!   across `(j, j + half_rot)`).
//!
//! For diffusion DiT per-axis subspace RoPE (FLUX / Wan / LTX, where each axis rotates within its
//! own `[axis_base .. axis_base + 2*d_a)` slice), use [`crate::SharedDiffusionOps::rope_nd_bf16`].
#![forbid(unsafe_code)]

use std::{fmt, mem::size_of};

use half::bf16;
use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

/// Rotary axis-allocation and frequency schedule for [`SharedMRoPeOps::encode_mrope_bf16`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum MRoPeMode {
    /// Qwen2.5-VL 3D `[T, H, W]` contiguous sections with global frequency `theta^(-j / half_rot)`.
    Contiguous3d = 0,
    /// Qwen3-VL / Qwen4 3D `[T, H, W]` interleaved sections with global frequency
    /// `theta^(-j / half_rot)`.
    Interleaved3d = 1,
    /// Qwen2.5-VL / Qwen3-VL 2D ViT spatial RoPE (`section = [0, d_h, d_w]`, local per-axis
    /// frequencies paired globally across `(j, j + half_rot)`).
    Vit2dLocalFreq = 2,
    /// Pixtral-ViT 2D spatial RoPE (`section = [0, d_h, d_w]`, even global frequencies for `H`
    /// and odd global frequencies for `W` paired globally across `(j, j + half_rot)`).
    Vit2dPixtral = 3,
}

impl MRoPeMode {
    /// Decodes a raw `u32` kernel mode value.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `raw` is not a known mode.
    pub fn try_from_u32(raw: u32) -> Result<Self> {
        match raw {
            0 => Ok(Self::Contiguous3d),
            1 => Ok(Self::Interleaved3d),
            2 => Ok(Self::Vit2dLocalFreq),
            3 => Ok(Self::Vit2dPixtral),
            other => Err(BackendError::InvalidArgs {
                kernel: "mrope_bf16",
                reason: format!("unknown MRoPeMode discriminant {other}"),
            }),
        }
    }
}

/// Declarative 2D/3D multimodal RoPE specification (`mrope_section`, `mode`, `theta`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MRoPeSectionSpec {
    /// Per-axis rotary pair counts `[t_pairs, h_pairs, w_pairs]` (`sum <= head_dim / 2`).
    pub mrope_section: [usize; 3],
    /// Axis-allocation and frequency schedule.
    pub mode: MRoPeMode,
    /// RoPE base frequency (`theta > 0`, e.g. `1_000_000.0` for Qwen-VL text or `10_000.0` for
    /// 2D ViT spatial RoPE).
    pub theta: f32,
}

impl MRoPeSectionSpec {
    /// Qwen2.5-VL contiguous 3D `[T, H, W]` multimodal RoPE (e.g. `[16, 24, 24]`).
    #[must_use]
    pub const fn qwen2_5_vl_3d(mrope_section: [usize; 3], theta: f32) -> Self {
        Self {
            mrope_section,
            mode: MRoPeMode::Contiguous3d,
            theta,
        }
    }

    /// Qwen3-VL / Qwen4 interleaved 3D `[T, H, W]` multimodal RoPE (e.g. `[24, 20, 20]` or
    /// `[11, 11, 10]`).
    #[must_use]
    pub const fn qwen3_vl_3d(mrope_section: [usize; 3], theta: f32) -> Self {
        Self {
            mrope_section,
            mode: MRoPeMode::Interleaved3d,
            theta,
        }
    }

    /// Qwen2.5-VL / Qwen3-VL 2D ViT spatial RoPE (`[0, head_dim / 4, head_dim / 4]`).
    #[must_use]
    pub const fn vit_2d(head_dim: usize, theta: f32) -> Self {
        let q = head_dim / 4;
        Self {
            mrope_section: [0, q, q],
            mode: MRoPeMode::Vit2dLocalFreq,
            theta,
        }
    }

    /// Pixtral-ViT 2D spatial RoPE (`[0, head_dim / 4, head_dim / 4]`).
    #[must_use]
    pub const fn pixtral_2d(head_dim: usize, theta: f32) -> Self {
        let q = head_dim / 4;
        Self {
            mrope_section: [0, q, q],
            mode: MRoPeMode::Vit2dPixtral,
            theta,
        }
    }

    /// Total rotary pair count `half_rot = s_t + s_h + s_w`.
    #[must_use]
    pub const fn half_rotary_dim(&self) -> usize {
        self.mrope_section[0] + self.mrope_section[1] + self.mrope_section[2]
    }

    /// Total rotated channels `rotary_dim = 2 * half_rot`.
    #[must_use]
    pub const fn rotary_dim(&self) -> usize {
        self.half_rotary_dim() * 2
    }

    /// Resolves which coordinate axis (`0 = T`, `1 = H`, `2 = W`) governs rotary pair `pair`.
    #[must_use]
    pub const fn axis_for_pair(&self, pair: usize) -> usize {
        let [s0, s1, s2] = self.mrope_section;
        match self.mode {
            MRoPeMode::Contiguous3d => {
                if pair < s0 {
                    0
                } else if pair < s0 + s1 {
                    1
                } else {
                    2
                }
            }
            MRoPeMode::Interleaved3d => {
                if pair % 3 == 1 && pair < s1 * 3 {
                    1
                } else if pair % 3 == 2 && pair < s2 * 3 {
                    2
                } else {
                    0
                }
            }
            MRoPeMode::Vit2dLocalFreq | MRoPeMode::Vit2dPixtral => {
                if pair < s1 {
                    1
                } else {
                    2
                }
            }
        }
    }

    /// Validates this specification against `head_dim`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `theta`, `head_dim`, or `mrope_section` are
    /// invalid.
    pub fn validate(&self, head_dim: usize) -> Result<()> {
        const K: &str = "MRoPeSectionSpec::validate";
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("head_dim ({head_dim}) must be non-zero even"),
            });
        }
        if !self.theta.is_finite() || self.theta <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("theta must be finite and > 0, got {}", self.theta),
            });
        }
        let [s0, s1, s2] = self.mrope_section;
        let half_rot = s0
            .checked_add(s1)
            .and_then(|v| v.checked_add(s2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "mrope_section sum overflow".to_owned(),
            })?;
        if half_rot == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "mrope_section sum must be non-zero".to_owned(),
            });
        }
        let rot_dim = half_rot
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "rotary_dim overflow".to_owned(),
            })?;
        if rot_dim > head_dim {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("2 * sum(mrope_section) ({rot_dim}) exceeds head_dim ({head_dim})"),
            });
        }
        match self.mode {
            MRoPeMode::Vit2dLocalFreq | MRoPeMode::Vit2dPixtral => {
                if s0 != 0 || s1 == 0 || s2 == 0 {
                    return Err(BackendError::InvalidArgs {
                        kernel: K,
                        reason: format!(
                            "2D ViT mRoPE requires section=[0, d_h > 0, d_w > 0], got {:?}",
                            self.mrope_section
                        ),
                    });
                }
                if self.mode == MRoPeMode::Vit2dPixtral && s1 != s2 {
                    return Err(BackendError::InvalidArgs {
                        kernel: K,
                        reason: format!(
                            "Pixtral 2D RoPE requires equal H/W pair counts, got {:?}",
                            self.mrope_section
                        ),
                    });
                }
            }
            MRoPeMode::Interleaved3d => {
                let h_last = if s1 == 0 { 0 } else { (s1 - 1) * 3 + 1 };
                let w_last = if s2 == 0 { 0 } else { (s2 - 1) * 3 + 2 };
                if (s1 > 0 && h_last >= half_rot) || (s2 > 0 && w_last >= half_rot) {
                    return Err(BackendError::InvalidArgs {
                        kernel: K,
                        reason: format!(
                            "interleaved mrope_section {:?} exceeds half_rot={half_rot}",
                            self.mrope_section
                        ),
                    });
                }
            }
            MRoPeMode::Contiguous3d => {}
        }
        Ok(())
    }
}

/// Uniform parameters for the `mrope_bf16` GPU/CPU kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MRoPeParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Number of attention heads `H`.
    pub num_heads: u32,
    /// Per-head dimension `D` (even).
    pub head_dim: u32,
    /// Per-axis rotary pair counts `[s_t, s_h, s_w]`.
    pub section: [u32; 3],
    /// [`MRoPeMode`] discriminant (`0..=3`).
    pub mode: u32,
    /// RoPE base frequency (`theta > 0`).
    pub theta: f32,
}
const _: () = assert!(size_of::<MRoPeParams>() == 32);

/// One contiguous visual (image or video) token span inside a multimodal LLM prompt sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultimodalSpan {
    /// Starting token index of this visual span in the LLM sequence.
    pub token_start: usize,
    /// Temporal grid dimension (`1` for still images, `>= 1` for video clips).
    pub grid_t: usize,
    /// Merged spatial grid height (after `spatial_merge_size` reduction).
    pub grid_h: usize,
    /// Merged spatial grid width (after `spatial_merge_size` reduction).
    pub grid_w: usize,
}

impl MultimodalSpan {
    /// Total merged LLM token count occupied by this visual span (`grid_t * grid_h * grid_w`).
    #[must_use]
    pub fn num_tokens(&self) -> Option<usize> {
        self.grid_t
            .checked_mul(self.grid_h)
            .and_then(|v| v.checked_mul(self.grid_w))
    }
}

/// Precomputed 3D `(T, H, W)` position IDs for a multimodal sequence, stored in `[num_tokens, 3]`
/// row-major layout directly consumable by [`SharedMRoPeOps::encode_mrope_bf16`] and
/// [`crate::SharedDiffusionOps::rope_nd_bf16`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MRoPePositions {
    /// Interleaved `[num_tokens, 3]` `i32` triples `[t_0, h_0, w_0, t_1, h_1, w_1, ...]`.
    pub pos_ids: Vec<i32>,
    /// Number of tokens in the sequence.
    pub num_tokens: usize,
    /// `max_pos + 1 - (start_pos + num_tokens)` (`0` for pure text, typically negative when 2D/3D
    /// visual spans are present). Subsequent 1D decode token at KV slot `kv_pos` uses
    /// `rope_pos = kv_pos + rope_delta`.
    pub rope_delta: i32,
}

impl MRoPePositions {
    /// Returns the `[T, H, W]` position triple at token index `idx`.
    #[must_use]
    pub fn at(&self, idx: usize) -> Option<[i32; 3]> {
        if idx >= self.num_tokens {
            return None;
        }
        let base = idx * 3;
        Some([
            self.pos_ids[base],
            self.pos_ids[base + 1],
            self.pos_ids[base + 2],
        ])
    }
}

/// Builds exact Qwen2.5-VL / Qwen3-VL 3D `(T, H, W)` multimodal sequence position IDs in
/// `[seq_len, 3]` layout along with `rope_delta` for mixed text + image + video sequences.
///
/// `spans` must be sorted in ascending `token_start` order and non-overlapping.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on out-of-bounds, overlapping, or zero-sized spans, or on
/// integer overflow.
pub fn build_mrope_3d_positions(
    seq_len: usize,
    spans: &[MultimodalSpan],
    start_pos: i32,
) -> Result<MRoPePositions> {
    const K: &str = "build_mrope_3d_positions";
    let mut pos_ids = vec![
        0_i32;
        seq_len.checked_mul(3).ok_or_else(|| {
            BackendError::InvalidArgs {
                kernel: K,
                reason: "seq_len * 3 overflow".to_owned(),
            }
        })?
    ];

    let mut cursor = 0_usize;
    let mut cur_pos = start_pos;
    let mut max_pos = start_pos.saturating_sub(1);

    for sp in spans {
        if sp.grid_t == 0 || sp.grid_h == 0 || sp.grid_w == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "visual span grid ({}, {}, {}) must be non-zero",
                    sp.grid_t, sp.grid_h, sp.grid_w
                ),
            });
        }
        let span_tokens = sp.num_tokens().ok_or_else(|| BackendError::InvalidArgs {
            kernel: K,
            reason: "visual span token count overflow".to_owned(),
        })?;
        let span_end =
            sp.token_start
                .checked_add(span_tokens)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "visual span end overflow".to_owned(),
                })?;
        if sp.token_start < cursor || span_end > seq_len {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "visual span [{}..{span_end}) out of bounds or overlapping (cursor={cursor}, \
                     seq_len={seq_len})",
                    sp.token_start
                ),
            });
        }

        // Leading text tokens: t == h == w == cur_pos.
        for i in cursor..sp.token_start {
            let base = i * 3;
            pos_ids[base] = cur_pos;
            pos_ids[base + 1] = cur_pos;
            pos_ids[base + 2] = cur_pos;
            max_pos = max_pos.max(cur_pos);
            cur_pos = cur_pos
                .checked_add(1)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "position counter overflow".to_owned(),
                })?;
        }

        // Visual tokens in row-major (t, h, w) order.
        let mut idx = sp.token_start;
        let mut span_max = cur_pos;
        for t in 0..sp.grid_t {
            let dt = i32::try_from(t).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "grid_t exceeds i32::MAX".to_owned(),
            })?;
            let pt = cur_pos
                .checked_add(dt)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "temporal position overflow".to_owned(),
                })?;
            for h in 0..sp.grid_h {
                let dh = i32::try_from(h).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "grid_h exceeds i32::MAX".to_owned(),
                })?;
                let ph = cur_pos
                    .checked_add(dh)
                    .ok_or_else(|| BackendError::InvalidArgs {
                        kernel: K,
                        reason: "height position overflow".to_owned(),
                    })?;
                for w in 0..sp.grid_w {
                    let dw = i32::try_from(w).map_err(|_| BackendError::InvalidArgs {
                        kernel: K,
                        reason: "grid_w exceeds i32::MAX".to_owned(),
                    })?;
                    let pw = cur_pos
                        .checked_add(dw)
                        .ok_or_else(|| BackendError::InvalidArgs {
                            kernel: K,
                            reason: "width position overflow".to_owned(),
                        })?;
                    let base = idx * 3;
                    pos_ids[base] = pt;
                    pos_ids[base + 1] = ph;
                    pos_ids[base + 2] = pw;
                    span_max = span_max.max(pt).max(ph).max(pw);
                    idx += 1;
                }
            }
        }
        max_pos = max_pos.max(span_max);
        cur_pos = span_max
            .checked_add(1)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "position counter overflow after visual span".to_owned(),
            })?;
        cursor = span_end;
    }

    // Trailing text tokens.
    for i in cursor..seq_len {
        let base = i * 3;
        pos_ids[base] = cur_pos;
        pos_ids[base + 1] = cur_pos;
        pos_ids[base + 2] = cur_pos;
        max_pos = max_pos.max(cur_pos);
        cur_pos = cur_pos
            .checked_add(1)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "position counter overflow".to_owned(),
            })?;
    }

    let seq_i32 = i32::try_from(seq_len).map_err(|_| BackendError::InvalidArgs {
        kernel: K,
        reason: "seq_len exceeds i32::MAX".to_owned(),
    })?;
    let rope_delta = if seq_len == 0 {
        0
    } else {
        (max_pos + 1) - (start_pos + seq_i32)
    };

    Ok(MRoPePositions {
        pos_ids,
        num_tokens: seq_len,
        rope_delta,
    })
}

/// Builds `[total_patches, 3]` `i32` `(t, h, w)` coordinates for a batch of ViT patch grids.
///
/// When `spatial_merge_size == 1`, patches are ordered in standard raster `(t, row, col)` order
/// (Pixtral-ViT / SigLIP). When `spatial_merge_size > 1` (e.g. `2` for Qwen2.5-VL / Qwen3-VL
/// NaViT), patches are ordered in `merge × merge` spatial-merge block-major order
/// `(t, block_r, block_c, inner_r, inner_c)` so each contiguous `merge^2` slice directly forms one
/// merged visual token.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if `spatial_merge_size == 0`, any grid dimension is zero,
/// `h`/`w` is not divisible by `spatial_merge_size`, or total count overflows.
pub fn build_vit_2d_positions(
    grids_thw: &[[usize; 3]],
    spatial_merge_size: usize,
) -> Result<Vec<i32>> {
    const K: &str = "build_vit_2d_positions";
    if spatial_merge_size == 0 {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "spatial_merge_size must be >= 1".to_owned(),
        });
    }
    let mut total_patches = 0_usize;
    for &[t, h, w] in grids_thw {
        if t == 0
            || h == 0
            || w == 0
            || !h.is_multiple_of(spatial_merge_size)
            || !w.is_multiple_of(spatial_merge_size)
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid grid_thw=[{t}, {h}, {w}] for spatial_merge_size={spatial_merge_size}"
                ),
            });
        }
        let n = t
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "patch count overflow".to_owned(),
            })?;
        total_patches = total_patches
            .checked_add(n)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "total patch count overflow".to_owned(),
            })?;
    }

    let mut pos_ids = Vec::with_capacity(total_patches.checked_mul(3).ok_or_else(|| {
        BackendError::InvalidArgs {
            kernel: K,
            reason: "pos_ids capacity overflow".to_owned(),
        }
    })?);

    for &[t, h, w] in grids_thw {
        let blocks_h = h / spatial_merge_size;
        let blocks_w = w / spatial_merge_size;
        for frame in 0..t {
            let ft = i32::try_from(frame).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "frame index exceeds i32::MAX".to_owned(),
            })?;
            for br in 0..blocks_h {
                for bc in 0..blocks_w {
                    for ir in 0..spatial_merge_size {
                        for ic in 0..spatial_merge_size {
                            let row =
                                i32::try_from(br * spatial_merge_size + ir).map_err(|_| {
                                    BackendError::InvalidArgs {
                                        kernel: K,
                                        reason: "row coordinate exceeds i32::MAX".to_owned(),
                                    }
                                })?;
                            let col =
                                i32::try_from(bc * spatial_merge_size + ic).map_err(|_| {
                                    BackendError::InvalidArgs {
                                        kernel: K,
                                        reason: "col coordinate exceeds i32::MAX".to_owned(),
                                    }
                                })?;
                            pos_ids.push(ft);
                            pos_ids.push(row);
                            pos_ids.push(col);
                        }
                    }
                }
            }
        }
    }
    Ok(pos_ids)
}

fn check_len(kernel: &'static str, name: &'static str, actual: usize, min: usize) -> Result<()> {
    if actual < min {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < required {min} bytes"),
        });
    }
    Ok(())
}

fn checked_bytes(kernel: &'static str, dims: &[usize], elem_bytes: usize) -> Result<usize> {
    let mut acc = elem_bytes;
    for &d in dims {
        acc = acc
            .checked_mul(d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "buffer byte length overflow".to_owned(),
            })?;
    }
    Ok(acc)
}

fn to_u32(kernel: &'static str, name: &'static str, value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| BackendError::InvalidArgs {
        kernel,
        reason: format!("dimension `{name}` ({value}) exceeds u32::MAX"),
    })
}

/// Pre-compiled backend-generic 2D/3D multimodal RoPE pipeline (`mrope_bf16`).
pub struct SharedMRoPeOps<B: Backend> {
    mrope_bf16: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedMRoPeOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedMRoPeOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedMRoPeOps<B> {
    /// Resolves the `mrope_bf16` kernel from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or pipeline compilation errors.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            mrope_bf16: lib.kernel("mrope_bf16")?,
        })
    }

    /// Encodes 2D/3D multimodal RoPE over `[num_tokens, num_heads, head_dim]` BF16 tensors given
    /// `[num_tokens, 3]` `i32` `(t, h, w)` coordinates (`y` may alias `x` for in-place rotation).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry, invalid `spec`, or undersized
    /// buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mrope_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        pos_ids: B::View<'_>,
        y: B::View<'_>,
        num_tokens: usize,
        num_heads: usize,
        head_dim: usize,
        spec: MRoPeSectionSpec,
    ) -> Result<()> {
        const K: &str = "SharedMRoPeOps::encode_mrope_bf16";
        if num_tokens == 0 || num_heads == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens and num_heads must be non-zero".to_owned(),
            });
        }
        spec.validate(head_dim)?;

        let x_bytes = checked_bytes(K, &[num_tokens, num_heads, head_dim], 2)?;
        let pos_bytes = checked_bytes(K, &[num_tokens, 3], 4)?;
        check_len(K, "x", x.len_bytes(), x_bytes)?;
        check_len(K, "pos_ids", pos_ids.len_bytes(), pos_bytes)?;
        check_len(K, "y", y.len_bytes(), x_bytes)?;

        let params = MRoPeParams {
            num_tokens: to_u32(K, "num_tokens", num_tokens)?,
            num_heads: to_u32(K, "num_heads", num_heads)?,
            head_dim: to_u32(K, "head_dim", head_dim)?,
            section: [
                to_u32(K, "section_t", spec.mrope_section[0])?,
                to_u32(K, "section_h", spec.mrope_section[1])?,
                to_u32(K, "section_w", spec.mrope_section[2])?,
            ],
            mode: spec.mode as u32,
            theta: spec.theta,
        };
        let total_pairs =
            num_heads
                .checked_mul(head_dim / 2)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "total_pairs overflow".to_owned(),
                })?;

        enc.set_kernel(&self.mrope_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, pos_ids)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((total_pairs.div_ceil(64), num_tokens, 1), (64, 1, 1))
    }
}

/// Convenience free function forwarding to [`SharedMRoPeOps::encode_mrope_bf16`].
///
/// # Errors
///
/// Propagates validation or encoding errors from [`SharedMRoPeOps::encode_mrope_bf16`].
#[allow(clippy::too_many_arguments)]
pub fn encode_mrope_bf16<B: Backend, E: KernelEncoder<B>>(
    ops: &SharedMRoPeOps<B>,
    enc: &mut E,
    x: B::View<'_>,
    pos_ids: B::View<'_>,
    y: B::View<'_>,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    spec: MRoPeSectionSpec,
) -> Result<()> {
    ops.encode_mrope_bf16(enc, x, pos_ids, y, num_tokens, num_heads, head_dim, spec)
}

/// Pure-Rust CPU reference execution of `mrope_bf16`, shared by the CPU backend registry and
/// host-side parity tests.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if parameters or slice lengths are invalid.
#[allow(clippy::cast_precision_loss)]
pub fn mrope_bf16_cpu(
    x: &[bf16],
    pos_ids: &[i32],
    y: &mut [bf16],
    params: &MRoPeParams,
) -> Result<()> {
    const K: &str = "mrope_bf16_cpu";
    let mode = MRoPeMode::try_from_u32(params.mode)?;
    let spec = MRoPeSectionSpec {
        mrope_section: [
            params.section[0] as usize,
            params.section[1] as usize,
            params.section[2] as usize,
        ],
        mode,
        theta: params.theta,
    };
    let t = params.num_tokens as usize;
    let h = params.num_heads as usize;
    let d = params.head_dim as usize;
    spec.validate(d)?;

    let total = t
        .checked_mul(h)
        .and_then(|v| v.checked_mul(d))
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: K,
            reason: "tensor element count overflow".to_owned(),
        })?;
    let pos_len = t.checked_mul(3).ok_or_else(|| BackendError::InvalidArgs {
        kernel: K,
        reason: "pos_ids length overflow".to_owned(),
    })?;
    if x.len() < total || y.len() < total || pos_ids.len() < pos_len {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "input or output slice shorter than params geometry".to_owned(),
        });
    }

    let half_d = d / 2;
    let half_rot = spec.half_rotary_dim();
    let s1 = spec.mrope_section[1];
    let s2 = spec.mrope_section[2];

    for tok in 0..t {
        let coords = [pos_ids[tok * 3], pos_ids[tok * 3 + 1], pos_ids[tok * 3 + 2]];
        for head in 0..h {
            let base = (tok * h + head) * d;
            for pair in 0..half_d {
                if pair >= half_rot {
                    let c0 = base + 2 * pair;
                    let c1 = c0 + 1;
                    y[c0] = x[c0];
                    y[c1] = x[c1];
                    continue;
                }
                let axis = spec.axis_for_pair(pair);
                let inv_freq = match mode {
                    MRoPeMode::Contiguous3d | MRoPeMode::Interleaved3d => {
                        params.theta.powf(-(pair as f32) / (half_rot as f32))
                    }
                    MRoPeMode::Vit2dLocalFreq => {
                        let (local_i, axis_d) = if pair < s1 {
                            (pair, s1)
                        } else {
                            (pair - s1, s2)
                        };
                        params.theta.powf(-(local_i as f32) / (axis_d as f32))
                    }
                    MRoPeMode::Vit2dPixtral => {
                        let freq_idx = if pair < s1 {
                            2 * pair
                        } else {
                            2 * (pair - s1) + 1
                        };
                        params.theta.powf(-(freq_idx as f32) / (half_rot as f32))
                    }
                };
                let ang = (coords[axis] as f32) * inv_freq;
                let (s, c) = ang.sin_cos();
                let p0 = base + pair;
                let p1 = base + half_rot + pair;
                let x0 = x[p0].to_f32();
                let x1 = x[p1].to_f32();
                y[p0] = bf16::from_f32(x0 * c - x1 * s);
                y[p1] = bf16::from_f32(x0 * s + x1 * c);
            }
        }
    }
    Ok(())
}
