//! `#[repr(C)]` uniform parameter structs matching `shaders/prim_ops.metal` and
//! `cuda/prim_ops.cu` (`clade:DES-504`).
#![forbid(unsafe_code)]

use crate::{
    error::{Result, TensorError},
    layout::{Layout, MAX_RANK},
};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct StridedCopyParams {
    pub(crate) numel: u32,
    pub(crate) rank: u32,
    pub(crate) offset: u32,
    pub(crate) _pad: u32,
    pub(crate) shape: [u32; MAX_RANK],
    pub(crate) strides: [u32; MAX_RANK],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct UnaryParams {
    pub(crate) count: u32,
    pub(crate) op: u32,
    pub(crate) alpha: f32,
    pub(crate) beta: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct BinaryBroadcastParams {
    pub(crate) numel: u32,
    pub(crate) rank: u32,
    pub(crate) op: u32,
    pub(crate) is_contig_same: u32,
    pub(crate) a_offset: u32,
    pub(crate) b_offset: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
    pub(crate) shape: [u32; MAX_RANK],
    pub(crate) a_strides: [u32; MAX_RANK],
    pub(crate) b_strides: [u32; MAX_RANK],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReduceParams {
    pub(crate) outer: u32,
    pub(crate) reduce_len: u32,
    pub(crate) inner: u32,
    pub(crate) op: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SoftmaxParams {
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) log_mode: u32,
    pub(crate) _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct WhereParams {
    pub(crate) numel: u32,
    pub(crate) rank: u32,
    pub(crate) c_offset: u32,
    pub(crate) a_offset: u32,
    pub(crate) b_offset: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
    pub(crate) shape: [u32; MAX_RANK],
    pub(crate) c_strides: [u32; MAX_RANK],
    pub(crate) a_strides: [u32; MAX_RANK],
    pub(crate) b_strides: [u32; MAX_RANK],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PhiloxParams {
    pub(crate) count: u32,
    pub(crate) mode: u32,
    pub(crate) seed_lo: u32,
    pub(crate) seed_hi: u32,
    pub(crate) off_lo: u32,
    pub(crate) off_hi: u32,
    pub(crate) p0: f32,
    pub(crate) p1: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct IndexSelectParams {
    pub(crate) outer: u32,
    pub(crate) src_dim: u32,
    pub(crate) idx_len: u32,
    pub(crate) inner: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GatherParams {
    pub(crate) outer: u32,
    pub(crate) src_dim: u32,
    pub(crate) idx_dim: u32,
    pub(crate) inner: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct BmmParams {
    pub(crate) batch: u32,
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) trans_a: u32,
    pub(crate) trans_b: u32,
    pub(crate) alpha: f32,
    pub(crate) beta: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Im2Col2dParams {
    pub(crate) batch: u32,
    pub(crate) c_in: u32,
    pub(crate) h_in: u32,
    pub(crate) w_in: u32,
    pub(crate) kh: u32,
    pub(crate) kw: u32,
    pub(crate) h_out: u32,
    pub(crate) w_out: u32,
    pub(crate) sh: u32,
    pub(crate) sw: u32,
    pub(crate) ph: u32,
    pub(crate) pw: u32,
    pub(crate) dh: u32,
    pub(crate) dw: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct StridedBmmParams {
    pub(crate) batch: u32,
    pub(crate) heads: u32,
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) trans_a: u32,
    pub(crate) trans_b: u32,
    pub(crate) _pad0: u32,
    pub(crate) a_batch_stride: u32,
    pub(crate) a_head_stride: u32,
    pub(crate) a_row_stride: u32,
    pub(crate) b_batch_stride: u32,
    pub(crate) b_head_stride: u32,
    pub(crate) b_row_stride: u32,
    pub(crate) c_batch_stride: u32,
    pub(crate) c_head_stride: u32,
    pub(crate) c_row_stride: u32,
    pub(crate) alpha: f32,
    pub(crate) beta: f32,
    pub(crate) _pad1: u32,
}

pub(crate) fn to_u32(v: usize, name: &str) -> Result<u32> {
    u32::try_from(v)
        .map_err(|_| TensorError::Shape(format!("{name}={v} exceeds u32 GPU kernel limit")))
}

pub(crate) fn pack_dims(dims: &[usize], name: &str) -> Result<[u32; MAX_RANK]> {
    if dims.len() > MAX_RANK {
        return Err(TensorError::Shape(format!(
            "{name} rank {} exceeds MAX_RANK={MAX_RANK}",
            dims.len()
        )));
    }
    let mut out = [0_u32; MAX_RANK];
    for (i, &d) in dims.iter().enumerate() {
        out[i] = to_u32(d, name)?;
    }
    Ok(out)
}

/// Detects zero-division broadcast fast paths when `a_layout` is contiguous:
/// - `1`: both `a` and `b` are contiguous (`a[i] op b[i]`)
/// - `2`: trailing contiguous broadcast (`a[outer, inner] op b[inner]`), `_pad0 = inner`
/// - `3`: row-scalar broadcast (`a[outer, inner] op b[outer, 1]`), `_pad0 = inner`
/// - `4`: middle-axis broadcast (`a[B, S, D] op b[B, 1, D]`, incl. strided narrow rows), `_pad0 =
///   D`, `_pad1 = S`, `b_strides[0] = outer_b_stride`
/// - `0`: general N-D strided broadcast
pub(crate) fn detect_binary_fast_mode(
    a_layout: &Layout,
    b_layout: &Layout,
    b_strides_out: &mut [u32; MAX_RANK],
) -> (u32, u32, u32) {
    if !a_layout.is_contiguous() {
        return (0, 0, 0);
    }
    if b_layout.is_contiguous() {
        return (1, 0, 0);
    }
    let dims = a_layout.dims();
    let bs = b_layout.strides();
    let rank = dims.len();
    if rank == 0 {
        return (0, 0, 0);
    }

    // Check Mode 2: leading zero strides (for dims > 1), contiguous suffix of size `inner`.
    let mut expected_stride = 1_usize;
    let mut suffix_start = rank;
    for d in (0..rank).rev() {
        if dims[d] == 1 {
            suffix_start = d;
            continue;
        }
        if bs[d] == expected_stride {
            expected_stride *= dims[d];
            suffix_start = d;
        } else {
            break;
        }
    }
    if (0..suffix_start).all(|d| dims[d] == 1 || bs[d] == 0) {
        let inner: usize = dims[suffix_start..].iter().product();
        if let Ok(inner_u32) = u32::try_from(inner)
            && inner_u32 > 0
        {
            return (2, inner_u32, 0);
        }
    }

    // Check Mode 3: trailing zero strides (`inner`), contiguous leading axes (`outer`).
    let mut zero_start = rank;
    for d in (0..rank).rev() {
        if dims[d] == 1 || bs[d] == 0 {
            zero_start = d;
        } else {
            break;
        }
    }
    if zero_start > 0 && zero_start < rank {
        let mut exp_s = 1_usize;
        let mut prefix_ok = true;
        for d in (0..zero_start).rev() {
            if dims[d] == 1 {
                continue;
            }
            if bs[d] != exp_s {
                prefix_ok = false;
                break;
            }
            exp_s *= dims[d];
        }
        if prefix_ok {
            let inner: usize = dims[zero_start..].iter().product();
            if let Ok(inner_u32) = u32::try_from(inner)
                && inner_u32 > 0
            {
                return (3, inner_u32, 0);
            }
        }
    }

    // Check Mode 4: `[B, S, D]` with `b_strides = [outer_stride, 0, 1]` (e.g. DiT adaLN narrow).
    if rank == 3
        && dims[0] > 1
        && dims[1] > 1
        && bs[1] == 0
        && (dims[2] == 1 || bs[2] == 1)
        && let (Ok(d_u32), Ok(s_u32), Ok(ostride_u32)) = (
            u32::try_from(dims[2]),
            u32::try_from(dims[1]),
            u32::try_from(bs[0]),
        )
    {
        b_strides_out[0] = ostride_u32;
        return (4, d_u32, s_u32);
    }

    (0, 0, 0)
}
