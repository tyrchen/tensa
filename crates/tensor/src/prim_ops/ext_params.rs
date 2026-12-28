//! `#[repr(C)]` parameter structs for extended zero-fallback primitive kernels (`clade:DES-545`
//! §2.4, `clade:PLAN-125` PR-3.1).
#![forbid(unsafe_code)]

/// `#[repr(C)]` parameters for `prim_cat_slice_i32`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct ExtCatSliceParams {
    pub(crate) outer: u32,
    pub(crate) src_dim: u32,
    pub(crate) dst_dim: u32,
    pub(crate) dst_offset: u32,
    pub(crate) inner: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
}

/// `#[repr(C)]` parameters for `prim_triangular_mask_f32`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct ExtTriMaskParams {
    pub(crate) batches: u32,
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) diagonal: i32,
    pub(crate) lower: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
}

/// `#[repr(C)]` parameters for `prim_cumsum_f32`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct ExtCumsumParams {
    pub(crate) outer: u32,
    pub(crate) len: u32,
    pub(crate) inner: u32,
    pub(crate) _pad: u32,
}

/// `#[repr(C)]` parameters for `prim_topk_f32`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct ExtTopkParams {
    pub(crate) outer: u32,
    pub(crate) len: u32,
    pub(crate) inner: u32,
    pub(crate) k: u32,
    pub(crate) largest: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
}

/// `#[repr(C)]` parameters for `prim_scatter_add_nd_f32`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct ExtScatterNdParams {
    pub(crate) outer: u32,
    pub(crate) dst_dim: u32,
    pub(crate) idx_dim: u32,
    pub(crate) inner: u32,
    pub(crate) accumulate: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
}

/// `#[repr(C)]` parameters for 2D pooling kernels (`max_pool2d`, `avg_pool2d`,
/// `adaptive_avg_pool2d`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct ExtPool2dParams {
    pub(crate) n: u32,
    pub(crate) c: u32,
    pub(crate) h: u32,
    pub(crate) w: u32,
    pub(crate) oh: u32,
    pub(crate) ow: u32,
    pub(crate) kh: u32,
    pub(crate) kw: u32,
    pub(crate) sh: u32,
    pub(crate) sw: u32,
    pub(crate) ph: u32,
    pub(crate) pw: u32,
}

/// `#[repr(C)]` parameters for `prim_grid_sample_2d_{fwd,bwd}_f32`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct ExtGridSampleParams {
    pub(crate) n: u32,
    pub(crate) c: u32,
    pub(crate) ih: u32,
    pub(crate) iw: u32,
    pub(crate) oh: u32,
    pub(crate) ow: u32,
    pub(crate) align_corners: u32,
    pub(crate) compute_d_input: u32,
}

/// `#[repr(C)]` parameters for `prim_{im2col,col2im}_3d_f32`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct ExtIm2Col3dParams {
    pub(crate) batch: u32,
    pub(crate) c_in: u32,
    pub(crate) d_in: u32,
    pub(crate) h_in: u32,
    pub(crate) w_in: u32,
    pub(crate) kd: u32,
    pub(crate) kh: u32,
    pub(crate) kw: u32,
    pub(crate) d_out: u32,
    pub(crate) h_out: u32,
    pub(crate) w_out: u32,
    pub(crate) sd: u32,
    pub(crate) sh: u32,
    pub(crate) sw: u32,
    pub(crate) pd: u32,
    pub(crate) ph: u32,
    pub(crate) pw: u32,
    pub(crate) dd: u32,
    pub(crate) dh: u32,
    pub(crate) dw: u32,
}

/// `#[repr(C)]` parameters for `prim_{rfft,irfft}_1d_f32`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct ExtFftParams {
    pub(crate) rows: u32,
    pub(crate) n: u32,
    pub(crate) freq_bins: u32,
    pub(crate) _pad: u32,
}

/// `#[repr(C)]` parameters for `prim_stft_frame_f32` and `prim_overlap_add_1d_f32`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct ExtStftFrameParams {
    pub(crate) batch: u32,
    pub(crate) sig_len: u32,
    pub(crate) frames: u32,
    pub(crate) n_fft: u32,
    pub(crate) hop_length: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
}
