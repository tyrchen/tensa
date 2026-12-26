//! Shared backend-generic 4-bit Walsh-Hadamard rotated KV cache kernels (`clade:DES-525`,
//! `clade:PLAN-121` Phase 3.2).
//!
//! Applies an orthogonal normalized Walsh-Hadamard transform (`H_D^T = H_D`, `H_D^2 = I_D`)
//! across `head_dim` to spread outlier channels uniformly before asymmetric 4-bit group
//! quantization (`group_size = min(32, head_dim)`). Because `H_D` is orthogonal and linear:
//! - `(H_D q) · (H_D k) = q · k` (zero inverse rotation on K inside the attention loop);
//! - `H_D (sum_i p_i H_D v_i) = sum_i p_i v_i` (a single inverse rotation on output `O`).

use std::fmt;

use tensa_core::{
    Backend, BackendError, DeviceBuffer, DeviceView, KernelEncoder, KernelLibrary, Placement,
    Result,
};

/// Canonical quantization group size for rotated 4-bit KV (`min(32, head_dim)`).
#[must_use]
pub const fn kv_rot_4b_group_size(head_dim: usize) -> usize {
    if head_dim < 32 { head_dim } else { 32 }
}

/// Validates that `head_dim` is a power of two in `{16, 32, 64, 128, 256}`.
#[must_use]
pub const fn is_valid_kv_rot_head_dim(head_dim: usize) -> bool {
    head_dim >= 16 && head_dim <= 256 && head_dim.is_power_of_two()
}

/// Uniform parameters for `tensa_kv_hadamard_rot_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvHadamardParams {
    /// Row count (`T * n_heads`).
    pub num_rows: u32,
    /// Per-head dimension (power of two in `16..=256`).
    pub head_dim: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
}

/// Uniform parameters for `tensa_kv_rot_quant_4b_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvRotQuant4bParams {
    /// Number of new tokens `T`.
    pub num_tokens: u32,
    /// Number of KV heads.
    pub n_kv_heads: u32,
    /// Per-head dimension (power of two in `16..=256`).
    pub head_dim: u32,
    /// Quantization group size (`min(32, head_dim)`).
    pub group_size: u32,
    /// Logical position of token `0`.
    pub start_pos: u32,
    /// Ring slot count (contiguous mode) or total physical slot capacity (paged mode).
    pub capacity: u32,
    /// `0` for contiguous/ring mode (`pos % capacity`); `> 0` for paged mode via `page_table`.
    pub page_size: u32,
    /// Length of `page_table` in pages (ignored when `page_size == 0`).
    pub num_pages: u32,
}

/// Uniform parameters for `tensa_kv_rot_dequant_4b_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvRotDequant4bParams {
    /// Number of physical `(slot, head)` rows to dequantize.
    pub num_rows: u32,
    /// Per-head dimension (power of two in `16..=256`).
    pub head_dim: u32,
    /// Quantization group size (`min(32, head_dim)`).
    pub group_size: u32,
    /// Non-zero to apply the self-inverse FWHT after dequantizing.
    pub unrotate: u32,
}

fn check_len<V: DeviceView>(
    kernel: &'static str,
    name: &'static str,
    view: &V,
    min_bytes: usize,
) -> Result<()> {
    let actual = view.len_bytes();
    if actual < min_bytes {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < required {min_bytes} bytes"),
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

/// Zero-allocation handle bundle for shared 4-bit Hadamard rotated KV kernels.
pub struct SharedKvRotOps<B: Backend> {
    hadamard_rot_bf16: B::Kernel,
    rot_quant_4b_bf16: B::Kernel,
    rot_dequant_4b_bf16: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedKvRotOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedKvRotOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedKvRotOps<B> {
    /// Resolves all rotated-KV kernels from a compiled `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or dummy buffer allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        Ok(Self {
            hadamard_rot_bf16: lib.kernel("tensa_kv_hadamard_rot_bf16")?,
            rot_quant_4b_bf16: lib.kernel("tensa_kv_rot_quant_4b_bf16")?,
            rot_dequant_4b_bf16: lib.kernel("tensa_kv_rot_dequant_4b_bf16")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    /// Applies normalized self-inverse FWHT on `[num_rows, head_dim]` BF16 (supports `x == y`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or small buffers.
    pub fn hadamard_rot_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        params: KvHadamardParams,
    ) -> Result<()> {
        const K: &str = "SharedKvRotOps::hadamard_rot_bf16";
        let rows = params.num_rows as usize;
        let hd = params.head_dim as usize;
        if rows == 0 || !is_valid_kv_rot_head_dim(hd) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid dims: rows={rows}, head_dim={hd}"),
            });
        }
        let req = checked_bytes(K, &[rows, hd], 2)?;
        check_len(K, "x_bf16", &x_bf16, req)?;
        check_len(K, "y_bf16", &y_bf16, req)?;
        enc.set_kernel(&self.hadamard_rot_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, y_bf16)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (32, 1, 1))
    }

    /// Applies FWHT and asymmetric 4-bit quantization into contiguous/ring or paged KV buffers.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions, mismatched `page_table`, or
    /// undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn rot_quant_4b_bf16(
        &self,
        enc: &mut B::Batch,
        in_bf16: B::View<'_>,
        page_table_u32: Option<B::View<'_>>,
        packed_u8: B::View<'_>,
        meta_f16: B::View<'_>,
        params: KvRotQuant4bParams,
    ) -> Result<()> {
        const K: &str = "SharedKvRotOps::rot_quant_4b_bf16";
        let t = params.num_tokens as usize;
        let nkv = params.n_kv_heads as usize;
        let hd = params.head_dim as usize;
        let gs = params.group_size as usize;
        let cap = params.capacity as usize;
        let ps = params.page_size as usize;
        let np = params.num_pages as usize;
        if t == 0
            || nkv == 0
            || !is_valid_kv_rot_head_dim(hd)
            || gs < 2
            || !gs.is_multiple_of(2)
            || !hd.is_multiple_of(gs)
            || cap == 0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid rot_quant_4b params: T={t}, nkv={nkv}, hd={hd}, gs={gs}, cap={cap}"
                ),
            });
        }
        let end_pos = (params.start_pos as usize).checked_add(t).ok_or_else(|| {
            BackendError::InvalidArgs {
                kernel: K,
                reason: "start_pos + num_tokens overflow".to_owned(),
            }
        })?;
        if (ps > 0) != page_table_u32.is_some() {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "page_table presence ({}) mismatches page_size ({ps})",
                    page_table_u32.is_some()
                ),
            });
        }
        if let Some(ref pt) = page_table_u32 {
            let paged_cap = np
                .checked_mul(ps)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "num_pages * page_size overflow".to_owned(),
                })?;
            if np == 0 || end_pos > paged_cap {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!(
                        "paged write end_pos={end_pos} exceeds mapped capacity {paged_cap}"
                    ),
                });
            }
            check_len(K, "page_table_u32", pt, checked_bytes(K, &[np], 4)?)?;
        }
        let num_groups = hd / gs;
        check_len(K, "in_bf16", &in_bf16, checked_bytes(K, &[t, nkv, hd], 2)?)?;
        check_len(
            K,
            "packed_u8",
            &packed_u8,
            checked_bytes(K, &[cap, nkv, hd / 2], 1)?,
        )?;
        check_len(
            K,
            "meta_f16",
            &meta_f16,
            checked_bytes(K, &[cap, nkv, num_groups, 2], 2)?,
        )?;
        let pt_view = match page_table_u32 {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        enc.set_kernel(&self.rot_quant_4b_bf16)?;
        enc.set_buffer(0, in_bf16)?;
        enc.set_buffer(1, pt_view)?;
        enc.set_buffer(2, packed_u8)?;
        enc.set_buffer(3, meta_f16)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((nkv, t, 1), (32, 1, 1))
    }

    /// Dequantizes 4-bit rotated KV rows back to BF16 (optionally applying inverse FWHT).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or undersized buffers.
    pub fn rot_dequant_4b_bf16(
        &self,
        enc: &mut B::Batch,
        packed_u8: B::View<'_>,
        meta_f16: B::View<'_>,
        out_bf16: B::View<'_>,
        params: KvRotDequant4bParams,
    ) -> Result<()> {
        const K: &str = "SharedKvRotOps::rot_dequant_4b_bf16";
        let rows = params.num_rows as usize;
        let hd = params.head_dim as usize;
        let gs = params.group_size as usize;
        if rows == 0
            || !is_valid_kv_rot_head_dim(hd)
            || gs < 2
            || !gs.is_multiple_of(2)
            || !hd.is_multiple_of(gs)
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid rot_dequant_4b params: rows={rows}, hd={hd}, gs={gs}"),
            });
        }
        let num_groups = hd / gs;
        check_len(
            K,
            "packed_u8",
            &packed_u8,
            checked_bytes(K, &[rows, hd / 2], 1)?,
        )?;
        check_len(
            K,
            "meta_f16",
            &meta_f16,
            checked_bytes(K, &[rows, num_groups, 2], 2)?,
        )?;
        check_len(K, "out_bf16", &out_bf16, checked_bytes(K, &[rows, hd], 2)?)?;
        enc.set_kernel(&self.rot_dequant_4b_bf16)?;
        enc.set_buffer(0, packed_u8)?;
        enc.set_buffer(1, meta_f16)?;
        enc.set_buffer(2, out_bf16)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (32, 1, 1))
    }
}

/// CPU reference normalized Walsh-Hadamard transform (in-place, power-of-two slice).
pub fn fwht_f32_inplace(xs: &mut [f32]) {
    let n = xs.len();
    if n <= 1 || !n.is_power_of_two() {
        return;
    }
    let mut len = 1usize;
    while len < n {
        let stride = len << 1;
        let mut base = 0usize;
        while base < n {
            for off in 0..len {
                if let (Some(&a), Some(&b)) = (xs.get(base + off), xs.get(base + off + len)) {
                    if let Some(dst0) = xs.get_mut(base + off) {
                        *dst0 = a + b;
                    }
                    if let Some(dst1) = xs.get_mut(base + off + len) {
                        *dst1 = a - b;
                    }
                }
            }
            base += stride;
        }
        len <<= 1;
    }
    let inv_sqrt = 1.0_f32 / (n as f32).sqrt();
    for v in xs.iter_mut() {
        *v *= inv_sqrt;
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, size_of};

    use super::*;

    #[test]
    fn test_should_pin_kv_rot_abi_and_cpu_fwht_orthogonality() {
        assert_eq!(size_of::<KvHadamardParams>(), 16);
        assert_eq!(align_of::<KvHadamardParams>(), 4);
        assert_eq!(size_of::<KvRotQuant4bParams>(), 32);
        assert_eq!(size_of::<KvRotDequant4bParams>(), 16);

        let a: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.37).sin()).collect();
        let b: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.71).cos()).collect();
        let dot_orig: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

        let mut ha = a.clone();
        let mut hb = b;
        fwht_f32_inplace(&mut ha);
        fwht_f32_inplace(&mut hb);
        let dot_rot: f32 = ha.iter().zip(hb.iter()).map(|(x, y)| x * y).sum();
        assert!((dot_orig - dot_rot).abs() < 1e-4);

        fwht_f32_inplace(&mut ha);
        let max_err = a
            .iter()
            .zip(ha.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-5, "FWHT self-inverse error {max_err}");
    }
}
