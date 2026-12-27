//! Native Metal / CUDA inference engine for NVIDIA `NemotronHForCausalLM`
//! (`Nemotron-Labs-Cascade-3-30B-A3B` and `nemotron_h` family, `clade:RFC-160`, `clade:PLAN-122`).
#![forbid(unsafe_code)]

pub mod config;
pub mod error;

pub use config::{
    AttnSlotIdx, BlockType, LayerIdx, LayerSlot, MambaSlotIdx, MlpSlotIdx, MlxQuantConfig,
    MoeSlotIdx, NemotronConfig, NemotronSchedule,
};
pub use error::{NemotronError, Result};
