//! Multi-GPU distributed training primitives for `tensa` (`clade:DES-545` §5.3, `clade:PLAN-125`
//! PR-8.1):
//! - Dynamic `libnccl.so.2` loader (`nccl_ffi`, isolated `unsafe`, zero compile-time link dep);
//! - Backend-neutral [`ProcessGroup`] (`SingleProcessGroup`, multi-threaded
//!   [`InProcessMockProcessGroup`]);
//! - Bucketed Distributed Data Parallel ([`BucketedDdp`]);
//! - ZeRO Stage 1 & Stage 2 sharded AdamW ([`ZeroAdamW`]).
#![deny(unsafe_code)]

pub mod ddp;
pub mod error;
pub mod group;
pub mod nccl_ffi;
pub mod zero;

pub use ddp::{BucketedDdp, DEFAULT_DDP_BUCKET_CAP_BYTES, DdpSyncStats};
pub use error::{DistError, Result};
pub use group::{InProcessMockProcessGroup, ProcessGroup, ReduceOp, SingleProcessGroup};
pub use nccl_ffi::{NcclComm, NcclDataType, NcclLibrary, NcclRedOp, NcclUniqueId};
pub use zero::{ZeroAdamW, ZeroAdamWConfig, ZeroShardPlan, ZeroStage};
