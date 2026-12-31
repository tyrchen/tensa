//! Adaptive VRAM tiering and block-offload / KV-placement planning across Apple Silicon
//! unified memory and NVIDIA CUDA GPUs (`movieroll/commons/vram_policy.py`, `clade:DES-578` §4).

use serde::{Deserialize, Serialize};

use crate::core::{
    config::SamplingMode,
    error::{MovieRollError, Result},
    quant::QuantFormat,
};

const GIB: u64 = 1024 * 1024 * 1024;

/// Live memory telemetry snapshot supplied by the runtime (`Backend` / `MemoryGuard`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceMemorySnapshot {
    /// Total device VRAM (or unified system RAM on Apple Silicon) in bytes.
    pub total_bytes: u64,
    /// Available / reclaimable headroom in bytes.
    pub available_bytes: u64,
    /// `true` on Apple Silicon / unified memory systems where CPU and GPU share DRAM.
    pub unified_memory: bool,
}

/// Explicit or automatically detected VRAM budget tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VramTier {
    /// Auto-detect from [`DeviceMemorySnapshot`].
    Auto,
    /// 8 GB consumer CUDA GPU (two-slot async offload, CPU KV, staged VAE, no concurrent playback).
    Tier8Gb,
    /// 12 GB consumer CUDA GPU.
    Tier12Gb,
    /// 16 GB consumer CUDA GPU.
    Tier16Gb,
    /// 24 GB consumer CUDA GPU (RTX 3090 / 4090).
    Tier24Gb,
    /// 32 GB consumer CUDA GPU (RTX 5090) or 32 GB Apple Silicon.
    Tier32Gb,
    /// >= 48 GB server GPU (A100 / H100 / H200) or >= 48 GB Apple Silicon unified memory.
    FullResident,
}

/// Placement policy for the 54-layer HieraKV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvPlacement {
    /// All 54 layers reside on GPU / unified memory.
    AllGpu,
    /// Shallow `full_history_block_num` (6) layers on GPU; deeper 48 sink-recent layers in pinned
    /// host memory with async prefetch.
    Hybrid,
    /// All 54 layers reside in pinned host memory with async prefetch.
    PinnedCpu,
}

/// Concrete memory execution plan derived by [`VramTierPlanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramPlan {
    /// Selected effective tier.
    pub tier: VramTier,
    /// Number of leading `MMDoubleStreamBlock` layers kept GPU-resident (`0..=num_blocks`).
    pub resident_blocks: usize,
    /// Whether remaining suffix blocks stream via two-slot async H2D offload.
    pub async_block_offload: bool,
    /// Placement strategy for HieraKV cache buffers.
    pub kv_placement: KvPlacement,
    /// Whether DiT and Streaming 3D VAE may stay co-resident for concurrent streaming playback.
    pub allow_stream_playback: bool,
    /// Whether high-channel (`C >= 512`) VAE decoder convolutions should stage weights from host.
    pub low_memory_vae: bool,
    /// Whether text encoders must be evicted immediately after prompt encoding before DiT load.
    pub stage_text_encoder_release: bool,
}

/// Stateless planner mapping device memory + weight format onto a safe [`VramPlan`].
#[derive(Debug, Clone, Copy, Default)]
pub struct VramTierPlanner;

impl VramTierPlanner {
    /// Computes a [`VramPlan`] and validates compatibility with `request_stream_playback`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::VramBudget`] if `request_stream_playback` is requested on a tier
    /// with `< 12 GiB` VRAM (where DiT + full streaming VAE cannot coexist safely).
    pub fn plan(
        snapshot: DeviceMemorySnapshot,
        requested_tier: VramTier,
        quant: QuantFormat,
        sampling_mode: SamplingMode,
        num_blocks: usize,
        request_stream_playback: bool,
    ) -> Result<VramPlan> {
        let tier = match requested_tier {
            VramTier::Auto => Self::auto_tier(snapshot, sampling_mode),
            explicit => explicit,
        };

        // On Apple Silicon unified memory (>= 24 GiB total with INT8, or >= 48 GiB with BF16),
        // when tier is Auto, keep all blocks resident without host<->device copies.
        if snapshot.unified_memory && requested_tier == VramTier::Auto {
            let total_gib = snapshot.total_bytes / GIB;
            let avail_gib = snapshot.available_bytes / GIB;
            let fits_resident = match quant {
                QuantFormat::Int8RowwiseW8A8 => total_gib >= 24 && avail_gib >= 12,
                QuantFormat::Bf16 | QuantFormat::Fp32 => total_gib >= 48 && avail_gib >= 24,
            };
            if fits_resident && tier != VramTier::Tier8Gb {
                return Ok(VramPlan {
                    tier,
                    resident_blocks: num_blocks,
                    async_block_offload: false,
                    kv_placement: KvPlacement::AllGpu,
                    allow_stream_playback: true,
                    low_memory_vae: total_gib < 32,
                    stage_text_encoder_release: total_gib < 64,
                });
            }
        }

        let is_int8 = quant == QuantFormat::Int8RowwiseW8A8;
        let plan = match tier {
            VramTier::Tier8Gb => VramPlan {
                tier,
                resident_blocks: 0,
                async_block_offload: true,
                kv_placement: KvPlacement::PinnedCpu,
                allow_stream_playback: false,
                low_memory_vae: true,
                stage_text_encoder_release: true,
            },
            VramTier::Tier12Gb => VramPlan {
                tier,
                resident_blocks: if is_int8 {
                    (num_blocks / 2).min(num_blocks)
                } else {
                    0
                },
                async_block_offload: true,
                kv_placement: KvPlacement::PinnedCpu,
                allow_stream_playback: true,
                low_memory_vae: true,
                stage_text_encoder_release: true,
            },
            VramTier::Tier16Gb => VramPlan {
                tier,
                resident_blocks: if is_int8 { num_blocks } else { num_blocks / 3 },
                async_block_offload: !is_int8,
                kv_placement: if is_int8 {
                    KvPlacement::Hybrid
                } else {
                    KvPlacement::PinnedCpu
                },
                allow_stream_playback: true,
                low_memory_vae: !is_int8,
                stage_text_encoder_release: true,
            },
            VramTier::Tier24Gb => VramPlan {
                tier,
                resident_blocks: if is_int8 {
                    num_blocks
                } else {
                    (num_blocks * 2) / 3
                },
                async_block_offload: !is_int8,
                kv_placement: KvPlacement::Hybrid,
                allow_stream_playback: true,
                low_memory_vae: false,
                stage_text_encoder_release: true,
            },
            VramTier::Tier32Gb => VramPlan {
                tier,
                resident_blocks: num_blocks,
                async_block_offload: false,
                kv_placement: KvPlacement::AllGpu,
                allow_stream_playback: true,
                low_memory_vae: false,
                stage_text_encoder_release: true,
            },
            VramTier::FullResident | VramTier::Auto => VramPlan {
                tier: VramTier::FullResident,
                resident_blocks: num_blocks,
                async_block_offload: false,
                kv_placement: KvPlacement::AllGpu,
                allow_stream_playback: true,
                low_memory_vae: false,
                stage_text_encoder_release: snapshot.total_bytes < 64 * GIB,
            },
        };

        if request_stream_playback && !plan.allow_stream_playback {
            return Err(MovieRollError::VramBudget(
                "stream_playback keeps DiT and Streaming 3D VAE resident simultaneously and \
                 requires at least 12 GiB VRAM; disable stream_playback on 8 GB GPUs"
                    .to_owned(),
            ));
        }

        Ok(plan)
    }

    fn auto_tier(snapshot: DeviceMemorySnapshot, _sampling_mode: SamplingMode) -> VramTier {
        let effective_bytes = if snapshot.available_bytes > 0 {
            snapshot
                .total_bytes
                .min(snapshot.available_bytes.saturating_mul(2))
        } else {
            snapshot.total_bytes
        };
        let effective_gib = effective_bytes / GIB;
        if effective_gib < 10 {
            VramTier::Tier8Gb
        } else if effective_gib < 14 {
            VramTier::Tier12Gb
        } else if effective_gib < 20 {
            VramTier::Tier16Gb
        } else if effective_gib < 28 {
            VramTier::Tier24Gb
        } else if effective_gib < 48 {
            VramTier::Tier32Gb
        } else {
            VramTier::FullResident
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_8gb_cuda_rejects_stream_playback_and_enables_offload() {
        let snap = DeviceMemorySnapshot {
            total_bytes: 8 * GIB,
            available_bytes: 7 * GIB,
            unified_memory: false,
        };
        assert!(
            VramTierPlanner::plan(
                snap,
                VramTier::Auto,
                QuantFormat::Int8RowwiseW8A8,
                SamplingMode::Distilled,
                54,
                true,
            )
            .is_err()
        );
        let plan = VramTierPlanner::plan(
            snap,
            VramTier::Auto,
            QuantFormat::Int8RowwiseW8A8,
            SamplingMode::Distilled,
            54,
            false,
        );
        assert!(plan.is_ok());
        if let Ok(p) = plan {
            assert_eq!(p.tier, VramTier::Tier8Gb);
            assert_eq!(p.resident_blocks, 0);
            assert!(p.async_block_offload);
            assert_eq!(p.kv_placement, KvPlacement::PinnedCpu);
        }
    }

    #[test]
    fn test_apple_silicon_64gb_keeps_all_54_blocks_resident() {
        let snap = DeviceMemorySnapshot {
            total_bytes: 64 * GIB,
            available_bytes: 48 * GIB,
            unified_memory: true,
        };
        let plan = VramTierPlanner::plan(
            snap,
            VramTier::Auto,
            QuantFormat::Int8RowwiseW8A8,
            SamplingMode::Distilled,
            54,
            true,
        );
        assert!(plan.is_ok());
        if let Ok(p) = plan {
            assert_eq!(p.resident_blocks, 54);
            assert!(!p.async_block_offload);
            assert_eq!(p.kv_placement, KvPlacement::AllGpu);
            assert!(p.allow_stream_playback);
            assert!(!p.stage_text_encoder_release);
        }
    }
}
