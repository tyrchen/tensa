//! Pure-Metal LTX-2.5 22B INT8-ConvRot Asymmetric Dual-Stream Audio-Video DiT and
//! `Embeddings1DConnector` (`clade:DES-419`, Phase 3 of `clade:PLAN-93`).

pub mod adaln;
pub mod config;
pub mod connector;
pub mod model;

pub use config::{DitError, LtxDitConfig};
pub use connector::Embeddings1DConnector;
pub use model::{DitOutput, DitWorkspace, FrameConditioningTimestep, LtxDitModel};
