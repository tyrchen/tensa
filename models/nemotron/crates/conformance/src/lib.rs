//! CPU FP32 golden reference oracle and synthetic checkpoint builders for `tensa-nemotron`
//! (`clade:RFC-160`, `clade:PLAN-122`).
#![forbid(unsafe_code)]

pub mod reference;

pub use reference::{
    Mamba2RefLayer, MlpRefLayer, MoeRefLayer, NemotronRefCache, NemotronRefLayer, NemotronRefModel,
    NopeAttnRefLayer, RouterRefSpec, mamba2_chunked_ssd_ref, mamba2_grouped_rmsnorm_gated_f32,
    mamba2_step_ref, moe_relu2_forward_ref, moe_sigmoid_bias_router_ref, nope_gqa_attention_ref,
    rmsnorm_f32,
};
