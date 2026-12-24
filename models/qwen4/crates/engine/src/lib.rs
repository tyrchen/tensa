//! Backend-generic, `#![forbid(unsafe_code)]` inference engine for `Qwen4-35B-A3B`
//! (`clade:DES-398` Phases M2 & M3, `clade:DES-439`).
//!
//! - Generic over [`qwen4_rs_backend::Qwen4Backend`] with static dispatch and zero runtime cost for
//!   the abstraction: Apple Metal (`tensa-metal`) and NVIDIA CUDA (`tensa-cuda`).
//!   [`DefaultBackend`] names the platform's backend.
//! - Encodes all 40 decoder layers (30 Gated DeltaNet + 10 QSA with automatic long-context sparse
//!   indexer + Layer-1 PLE + 81 Hyper-Connections + 40 End-to-End Fused MoE + 6-bit `lm_head` + GPU
//!   Top-P/Argmax) + single-command-list Lightning MTP (`K` draft + `K + 1` verify) onto the GPU.
#![forbid(unsafe_code)]

pub mod cache;
pub mod config;
pub mod dflash2;
pub mod disk_ple;
pub mod error;
pub mod expert_cache;
pub mod lora;
pub mod model;
pub mod mtp;
pub mod nvme_store;
pub mod paged_kv;
pub mod session;
pub mod snapshot;
pub mod vocab;

pub use cache::{GdnStateDtype, LayerCache, ModelCache, Scratch, VerifyTrace};
pub use config::{NgramLayout, QuantConfig, Qwen4Config, RopeParams, TextConfig};
pub use dflash2::{
    AdaptiveDFlash2Controller, DFLASH2_MAX_BLOCK, DFlash2Config, DFlash2DepthModel, DFlash2Model,
    DFlash2Session, DFlash2Stats, DFlash2WeightFormat,
};
pub use disk_ple::ple_disk_from_env;
pub use error::{EngineError, Result};
pub use expert_cache::{EXPERT_SLAB_BYTES, ExpertCacheStats, ExpertSlabCache};
pub use lora::{
    LoraAdapter, LoraConfig, LoraMatrixPair, LoraTargetModule, lora_dir_from_env,
    parse_lora_tensor_name,
};
pub use model::{
    BatchedDecodeWorkspace, BatchedMtpSlotOutcome, BatchedSlotSampling, BatchedTokenInput,
    GenReport, PendingBatchedDecode, Qwen4Model,
};
pub use mtp::{
    AdaptiveDraftVocab, AdaptiveMtpController, DRAFT_SHORTLIST_VOCAB, DegenerateLoopDetector,
    DinkelbachDepthModel, GrammarDriver, MaskAction, MtpHead, MtpReport, PromptLookupDrafter,
    SamplingConfig, StreamGenerationStats,
};
pub use nvme_store::{
    DEFAULT_MAX_SPILL_BYTES, NvmeColdStore, default_spill_dir, nvme_async_inflight_hits,
};
pub use paged_kv::{
    EvictedPage, MIN_HOT_PAGES, PAGE_MASK, PAGE_SHIFT, PAGE_TOKENS, PageAllocOutcome, PageFault,
    PageTable, PagedKvConfig, Q4_GROUP_SIZE, QsaKvMode, RemapOutcome,
    partition_indices_by_hot_pages, q4_page_bytes,
};
pub use session::{BatchedSlotPrep, StreamSession, StreamStepOutcome, slot_sampling_views};
pub use snapshot::{
    LoadedSnapshot, ModelFingerprint, QsaLayerSnapshotMeta, SNAPSHOT_SCHEMA_VERSION,
    SavedSnapshotInfo, SnapshotManifest, default_snapshot_dir, delete_cache_snapshot,
    list_cache_snapshots, load_cache_snapshot, save_cache_snapshot, validate_snapshot_name,
};
pub use vocab::{ModelLoadOptions, VocabProjectionMap, build_zh_en_vocab_keep_ids};

/// The platform's GPU backend: Apple Metal on macOS when `cuda` feature is inactive.
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub type DefaultBackend = tensa_metal::MetalContext;
/// The platform's GPU backend: NVIDIA CUDA outside macOS or when `cuda` feature is enabled.
#[cfg(any(feature = "cuda", not(target_os = "macos")))]
pub type DefaultBackend = tensa_cuda::CudaContext;
