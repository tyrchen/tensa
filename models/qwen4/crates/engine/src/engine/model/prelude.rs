pub(super) use std::{
    collections::HashMap,
    ops::ControlFlow,
    path::Path,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};

pub(super) use half::bf16;
pub(super) use tensa_qwen4_backend::{
    Backend, BackendError, BatchOptions, BatchedMtpSampleParams, BatchedSampleSlotDesc,
    CommandList, DFlashCaptureParams, DeviceBuffer, DeviceCaps, DeviceView, EmbedParams, GdnParams,
    GdnVarlenPrefillSlotDesc, GgufMoeWeight, HcMixParams, HcNormParams, IndexerMropeParams,
    IndexerParams, IndexerRopeOffsetParams, KernelEncoder, MTP_SPARSE_DIST_M, MarlinWeight,
    MoeParams, MxfpFormat, MxfpWeight, PendingWork, Placement, PleGateParams, PleHashParams,
    QsaDenseIdxParams, QsaMropeParams, QsaParams, QsaRemapParams, QsaRopeOffsetParams, QuantWeight,
    Qwen4Backend, Qwen4Kernels, Qwen4QuantExt, Qwen4WeightsExt, RequantParams, ResidencySet,
    SafetensorsRepo, SpecTreeMetaW8, SpecTreeSampleW8, TreeDeltaPenaltyParams, VisionScatterParams,
    should_requantize_shared_tensor,
};

pub(super) use super::{
    Qwen4Model,
    batched_types::{
        BatchedDecodeWorkspace, BatchedMtpK2Workspace, BatchedMtpK3Workspace,
        BatchedMtpSlotOutcome, BatchedMtpWorkspace, BatchedSlotSampling, BatchedTokenInput,
        GDN_REPLAY_HEAD_BYTES, GDN_SLOT_DESC_BYTES, GDN_VERIFY_1WRITE_SLOT_DESC_BYTES,
        GDN_VERIFY2_SLOT_DESC_BYTES, GDN_VERIFY3_SLOT_DESC_BYTES, PLE_SLOT_DESC_BYTES,
        PendingBatchedDecode, PendingInject, QSA_SLOT_DESC_BYTES,
    },
    block_hc::encode_hc_block,
    block_moe::{encode_moe_block, encode_moe_block_paged},
    block_qsa::{encode_qsa_block, encode_qsa_block_tree_w8, encode_qsa_block_with_mrope},
    block_qsa_nvme::encode_qsa_block_nvme,
    loader_weights::{
        detect_prefix_and_fold, load_gdn, load_hc, load_moe, load_moe_paged, load_ple, load_qsa,
        load_quant_linear,
    },
    lora_embed::{extract_quant_embed_row, qwen4_extract_bf16_row_topk_logprobs},
    startup_page_in_from_env,
    weights::{
        DFlashLeviathanViews, DFlashTreeSampleViews, GatedResidual, Gdn, GenReport, Layer,
        LinearWeight, Mixer, Moe, MoeRoutedWeights, PenaltyBuffers, PendingDFlashCommit, Ple,
        PleTable, PleTableRef, Qsa, ResidentPleBuffers, ple_progressive_from_env,
    },
};
pub(super) use crate::{
    core::{DenseBits, PagedKvPolicy, PleBits, SamplingParams, VocabFilter},
    engine::{
        accelerator::{
            DEFAULT_SOLO_PREFILL_WINDOW_CHUNKS, PrefillAccelerator, PrefillAcceleratorFactory,
            Qwen4PrefillContext, cache_allows_prefill_accelerator, finalize_pending_accelerator,
        },
        cache::{
            GdnStateDtype, LayerCache, MAX_PAGED_WRITE_SLOTS, ModelCache, Scratch, VerifyTrace,
        },
        config::{NgramLayout, Qwen4Config, TextConfig},
        dflash2::{
            DFLASH2_MAX_BLOCK, DFLASH2_SPARSE_M, DFlash2Config, DFlash2Model, DFlash2Session,
            DraftProposal, dflash2_dir_from_env,
        },
        disk_ple::{DiskPleTable, ple_disk_from_env},
        error::{EngineError, Result},
        expert_cache::{
            ExpertCacheStats, ExpertSlabCache, LayerExpertDiskLayout, expert_cache_mib_from_env,
        },
        lora::{
            LoraAdapter, LoraBoundSlice, LoraProjectionHook, LoraTargetModule, lora_dir_from_env,
        },
        mtp::{
            GrammarDriver, MtpHead, MtpReport, PromptLookupDrafter, SamplingConfig,
            StreamGenerationStats, matched_draft_len,
        },
        paged_kv::{
            PAGE_MASK, PAGE_SHIFT, PAGE_TOKENS, PagePartitionPlan, PagedKvConfig, QsaKvMode,
        },
        session::{StreamSession, StreamStepOutcome},
        snapshot::{
            LoadedSnapshot, ModelFingerprint, SavedSnapshotInfo, default_snapshot_dir,
            delete_cache_snapshot, list_cache_snapshots, load_cache_snapshot, save_cache_snapshot,
        },
        vision::{LazyVisionTower, MultimodalChunkInput, MultimodalQsaView},
        vocab::{ModelLoadOptions, VocabProjectionMap, build_zh_en_vocab_keep_ids},
    },
};
