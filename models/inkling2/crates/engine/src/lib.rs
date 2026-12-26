//! Native backend-generic `inkling2_loop` (Inkling-2 / Neutrino-2 architecture) looped MoE
//! inference engine for Tensa (`clade:DES-525`, `clade:RES-289`, `clade:PLAN-121`).
//!
//! Consolidated into a single model crate per `clade:RFC-157` with `#![forbid(unsafe_code)]`,
//! compile-time separation of physical layers (`PhysLayerIdx`), logical cache slots
//! (`CacheSlotIdx`), and forward visit steps (`VisitStepIdx`), plus a pluggable
//! [`Inkling2WeightBackend`] trait.
#![forbid(unsafe_code)]

pub mod cache;
pub mod config;
pub mod error;
mod kernel_params;
pub mod kernels;
pub mod model;
mod model_aux;
pub mod schedule;
pub mod weights;
mod weights_io;

pub use cache::{KvSlot, LoopedStateCache, SlotConvOffsets};
pub use config::{Inkling2Config, Inkling2MtpConfig, Inkling2TextConfig, LoopConfig};
pub use error::{Inkling2Error, Result};
pub use kernels::{
    InkAttnResParams, InkDynamicSConvParams, InkElemParams, InkEmbedNormParams, InkKvAppendParams,
    InkLinearParams, InkMoeRouterParams, InkMsgGateParams, InkRelBiasAttnParams, InkRmsNormParams,
    InkStaticSConvParams, Inkling2Backend, Inkling2Kernels,
};
pub use model::Inkling2Model;
pub use model_aux::ForwardOutput;
pub use schedule::{
    CacheSlotIdx, LayerAttentionKind, LogicalStep, LoopedSchedule, PhysLayerIdx, VisitStepIdx,
};
pub use weights::{
    Inkling2SideWeights, Inkling2WeightBackend, LayerAttnNorms, LayerKvSConv, LayerSideWeights,
    LinearTag, OfficialMixedWeights,
};
