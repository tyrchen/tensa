//! Complete `#![forbid(unsafe_code)]` 40-layer `Qwen4Model`, generic over the GPU backend
//! (`clade:DES-398` Phase M2, `clade:DES-439`).
//!
//! Encodes all 40 decoder layers (30 Gated DeltaNet, 10 QSA, Layer-1 PLE, 81 Hyper-Connections,
//! 40 End-to-End Fused 256-Expert MoE, 6-bit `lm_head`, and GPU Argmax) into **ONE single
//! command list** (one `MTLComputeCommandEncoder` on Metal) over pre-allocated static
//! [`crate::engine::Scratch`] slots, achieving `< 0.2 ms` host CPU encoding per token and zero
//! per-step GPU allocations.

mod accessors;
mod batched_decode;
mod batched_indirect;
mod batched_mtp_k1;
mod batched_mtp_k1_graph;
mod batched_mtp_k2;
mod batched_mtp_k2_commit;
mod batched_mtp_k2_graph;
mod batched_mtp_k3;
mod batched_mtp_k3_commit;
mod batched_mtp_k3_graph;
mod batched_prefill;
mod batched_prefill_layers;
mod batched_sampling;
mod batched_submit;
mod batched_types;
mod block_hc;
mod block_moe;
mod block_qsa;
mod block_qsa_nvme;
mod forward;
mod forward_head;
mod generate;
mod generate_stream;
mod loader;
mod loader_repack;
mod loader_weights;
mod lora_embed;
mod prelude;
mod profile;
mod verify_commit;
mod warmup_prefill;
mod weights;

pub(crate) use batched_types::PendingInject;
pub use batched_types::{
    BatchedDecodeWorkspace, BatchedMtpSlotOutcome, BatchedSlotSampling, BatchedTokenInput,
    PendingBatchedDecode,
};
pub(crate) use block_hc::encode_hc_block;
pub(crate) use block_moe::encode_moe_block;
pub(crate) use block_qsa::{
    encode_qsa_block, encode_qsa_block_with_mrope, encode_qsa_core_from_in_proj,
};
pub(crate) use block_qsa_nvme::encode_qsa_block_nvme;
pub(crate) use loader_weights::{load_hc, load_moe, load_qsa, load_quant_linear};
use prelude::*;
pub use weights::GenReport;
pub(crate) use weights::{
    DFlashLeviathanViews, DFlashTreeSampleViews, GatedResidual, Gdn, Layer, LinearWeight, Mixer,
    Moe, MoeRoutedWeights, PendingDFlashCommit, Ple, PleTable, PleTableRef, Qsa,
    ResidentPleBuffers,
};

/// Complete 40-layer Qwen4-35B-A3B model on GPU backend `B` (+ optional embedded Lightning
/// MTP speculative draft head).
#[derive(Debug)]
pub struct Qwen4Model<B: Backend> {
    pub(crate) ctx: Arc<B>,
    pub(crate) pipes: Qwen4Kernels<B>,
    pub(crate) config: Qwen4Config,
    pub(crate) embed: QuantWeight<B>,
    pub(super) layers: Vec<Layer<B>>,
    pub(super) final_hc: GatedResidual<B>,
    pub(crate) lm_head: LinearWeight<B>,
    pub(crate) vocab_map: Option<Arc<VocabProjectionMap<B>>>,
    pub(crate) mtp: Option<MtpHead<B>>,
    pub(crate) dflash2: Option<Arc<DFlash2Model<B>>>,
    pub(crate) vision: LazyVisionTower<B>,
    pub(super) eos_token_id: i32,
    pub(super) gdn_state_dtype: GdnStateDtype,
    pub(super) paged_kv_policy: PagedKvPolicy,
    pub(super) paged_kv_threshold: u32,
    pub(super) paged_kv_mode: QsaKvMode,
    pub(super) paged_kv_hot_tokens: u32,
    pub(super) paged_kv_spill_dir: Option<std::path::PathBuf>,
    pub(super) kv_snapshot_dir: std::path::PathBuf,
    pub(super) snapshot_fingerprint: ModelFingerprint,
    pub(super) expert_cache: Option<Arc<ExpertSlabCache<B>>>,
    pub(super) lora_adapter: Option<Arc<LoraAdapter<B>>>,
    pub(super) prefill_accelerator: Option<Box<dyn PrefillAccelerator<B>>>,
    pub(super) prefill_accelerated_chunks: AtomicUsize,
    pub(super) _residency: Option<B::Residency>,
}

pub(super) fn startup_page_in_from_env() -> bool {
    !matches!(
        std::env::var("TENSA_STARTUP_PAGE_IN")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}
