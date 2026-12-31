//! `#[repr(C)]` uniform parameter structs matching the `vision_train_f32.{metal,cu}` ABI.

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct F32GemmAccParams {
    pub(super) m: u32,
    pub(super) k: u32,
    pub(super) n: u32,
    pub(super) alpha: f32,
    pub(super) beta: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Col2ImParams {
    pub(super) batch: u32,
    pub(super) c_in: u32,
    pub(super) h_in: u32,
    pub(super) w_in: u32,
    pub(super) h_out: u32,
    pub(super) w_out: u32,
    pub(super) kh: u32,
    pub(super) kw: u32,
    pub(super) sh: u32,
    pub(super) sw: u32,
    pub(super) ph: u32,
    pub(super) pw: u32,
    pub(super) beta: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct DeformCol2ImParams {
    pub(super) batch: u32,
    pub(super) c_in: u32,
    pub(super) h: u32,
    pub(super) w: u32,
    pub(super) l1_scale: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct GroupNormBwdParams {
    pub(super) batch: u32,
    pub(super) channels: u32,
    pub(super) hw: u32,
    pub(super) num_groups: u32,
    pub(super) eps: f32,
    pub(super) has_affine: u32,
    pub(super) beta: f32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct LayerNormBwdParams {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) eps: f32,
    pub(super) has_affine: u32,
    pub(super) beta: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct ActBwdParams {
    pub(super) count: u32,
    pub(super) act_mode: u32,
    pub(super) beta: f32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct GeGluBwdParams {
    pub(super) rows: u32,
    pub(super) half_dim: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct MhaSdpaBwdParams {
    pub(super) batch: u32,
    pub(super) num_heads: u32,
    pub(super) q_len: u32,
    pub(super) k_len: u32,
    pub(super) head_dim: u32,
    pub(super) scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct UpsampleBwdParams {
    pub(super) bc_count: u32,
    pub(super) h_in: u32,
    pub(super) w_in: u32,
    pub(super) h_out: u32,
    pub(super) w_out: u32,
    pub(super) beta: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Pool2x2BwdParams {
    pub(super) batch: u32,
    pub(super) channels: u32,
    pub(super) h_in: u32,
    pub(super) w_in: u32,
    pub(super) beta: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct GlobalPoolBwdParams {
    pub(super) bc_count: u32,
    pub(super) hw: u32,
    pub(super) beta: f32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct PixelShuffleBwdParams {
    pub(super) batch: u32,
    pub(super) c_out: u32,
    pub(super) h_in: u32,
    pub(super) w_in: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct ChannelModBwdParams {
    pub(super) batch: u32,
    pub(super) channels: u32,
    pub(super) hw: u32,
    pub(super) mode: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct SplitChannelsParams {
    pub(super) batch: u32,
    pub(super) c1: u32,
    pub(super) c2: u32,
    pub(super) hw: u32,
    pub(super) beta_a: f32,
    pub(super) beta_b: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct MseLossParams {
    pub(super) count: u32,
    pub(super) grad_scale: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct EmaLerpParams {
    pub(super) count: u32,
    pub(super) decay: f32,
}
