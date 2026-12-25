//! `#[repr(C)]` uniform parameter structs matching `shaders/prim_ops.metal` and
//! `cuda/prim_ops.cu` (`clade:DES-504`).
#![forbid(unsafe_code)]

use crate::{
    error::{Result, TensorError},
    layout::MAX_RANK,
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
