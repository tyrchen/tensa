//! Compile-time-distinct layer indices and precomputed looped execution schedule
//! (`clade:DES-525` §4.1, `clade:RES-289`).
//!
//! Separates physical weight indices (`0..24`), logical KV/SConv cache slots (`0..48`), and
//! forward visit-order steps (`0..48`) into distinct newtypes so a physical layer index can never
//! silently alias a cache slot across loop passes.

use crate::{
    config::Inkling2TextConfig,
    error::{Inkling2Error, Result},
};

/// Physical weight layer index (`0..num_hidden_layers`, e.g. `0..24`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PhysLayerIdx(pub u16);

impl PhysLayerIdx {
    /// Converts to `usize` for slice indexing.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Logical KV/SConv cache slot index (`0..total_logical_layers`, e.g. `0..48`).
///
/// Mapping matches `transformers@96b513c3e707` and `llama.cpp@cbe12fcefd4a`:
/// - Prelude `0..core_start` -> slot `0..core_start`
/// - Loop pass `0` (`core_start..core_end`) -> slot `core_start..core_end`
/// - Postlude `core_end..num_phys` -> slot `core_end..num_phys`
/// - Loop pass `p >= 1` (`r in 0..core_len`) -> slot `num_phys + (p - 1) * core_len + r`
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheSlotIdx(pub u16);

impl CacheSlotIdx {
    /// Converts to `usize` for slice indexing.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Forward execution visit-order step (`0..total_logical_layers`), used for MTP / EAGLE-3 tap
/// capture (`target_layer_ids`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VisitStepIdx(pub u16);

impl VisitStepIdx {
    /// Converts to `usize`.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Attention mechanism applied at a logical step.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum LayerAttentionKind {
    /// Local sliding-window attention (`window_size = 1024`, static K/V SConv, no log-scale).
    Sliding {
        /// Sliding window span in tokens.
        window_size: usize,
    },
    /// Global full causal attention (3-query AttnRes, dynamic K/V SConv, log-scale `tau(pos)`).
    Full {
        /// Position floor `n_floor` (`8192`).
        log_scale_floor: usize,
        /// Log-scaling slope `alpha` (`0.1`).
        log_scale_alpha: f32,
    },
}

impl LayerAttentionKind {
    /// Returns `true` when this step uses local sliding-window attention.
    #[inline]
    #[must_use]
    pub const fn is_sliding(self) -> bool {
        matches!(self, Self::Sliding { .. })
    }
}

/// One logical decoder step in the unrolled execution order.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LogicalStep {
    /// Sequential visit index (`0..total_logical_layers`).
    pub visit: VisitStepIdx,
    /// Physical weight layer read by this step.
    pub phys: PhysLayerIdx,
    /// Independent KV & SConv state cache slot owned by this step.
    pub slot: CacheSlotIdx,
    /// Loop pass index (`0` for prelude, postlude, and pass 0; `1..num_passes` for later passes).
    pub pass: u8,
    /// Index inside `[core_start, core_end)` when `pass > 0`, else `None`.
    pub loop_rel_idx: Option<u16>,
    /// `true` when `phys % n_layers_per_attn_res_block == 0` (starts a fresh residual block).
    pub is_block_boundary: bool,
    /// `true` on the first layer of `pass >= 1`, where `(cur, blocks)` restart from prelude state
    /// and the previous pass's bank is snapshotted with the `+1` boundary offset.
    pub is_loop_restart: bool,
    /// `true` immediately before entering pass 0 of the looped core (`visit == core_start`),
    /// where `(pre_loop_cur, pre_loop_blocks)` are captured.
    pub captures_prelude: bool,
    /// Attention regime (SWA vs Full).
    pub attn_kind: LayerAttentionKind,
}

/// Immutable precomputed looped execution schedule built once from [`Inkling2TextConfig`].
#[derive(Debug, Clone)]
pub struct LoopedSchedule {
    steps: Vec<LogicalStep>,
    num_phys_layers: usize,
    num_cache_slots: usize,
    slot_attn_kinds: Vec<LayerAttentionKind>,
    max_block_stack_depth: usize,
}

impl LoopedSchedule {
    /// Builds and validates the logical execution schedule for `cfg`.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidConfig`] if `cfg` is invalid or overflows `u16` indices.
    pub fn from_config(cfg: &Inkling2TextConfig) -> Result<Self> {
        cfg.validate()?;
        let n_phys = cfg.num_hidden_layers;
        let lc = cfg.loop_config;
        let core_len = lc.core_end - lc.core_start;
        let n_slots = cfg.total_logical_layers();
        if n_slots > usize::from(u16::MAX) {
            return Err(Inkling2Error::InvalidConfig(format!(
                "total logical layers {n_slots} exceeds u16::MAX"
            )));
        }

        let attn_for_phys = |phys: usize| -> LayerAttentionKind {
            if cfg.is_swa_layer(phys) {
                LayerAttentionKind::Sliding {
                    window_size: cfg.sliding_window_size,
                }
            } else {
                LayerAttentionKind::Full {
                    log_scale_floor: cfg.log_scaling_n_floor,
                    log_scale_alpha: cfg.log_scaling_alpha,
                }
            }
        };

        let mut steps = Vec::with_capacity(n_slots);
        let mut visit = 0u16;
        let blk = cfg.n_layers_per_attn_res_block;

        // 1. Prelude: 0..core_start
        for ip in 0..lc.core_start {
            steps.push(LogicalStep {
                visit: VisitStepIdx(visit),
                phys: PhysLayerIdx(ip as u16),
                slot: CacheSlotIdx(ip as u16),
                pass: 0,
                loop_rel_idx: None,
                is_block_boundary: ip.is_multiple_of(blk),
                is_loop_restart: false,
                captures_prelude: false,
                attn_kind: attn_for_phys(ip),
            });
            visit += 1;
        }

        // 2. Looped core: num_passes iterations over core_start..core_end
        for pass in 0..lc.num_passes {
            for (r, ip) in (lc.core_start..lc.core_end).enumerate() {
                let slot = if pass == 0 {
                    ip
                } else {
                    n_phys + (pass - 1) * core_len + r
                };
                steps.push(LogicalStep {
                    visit: VisitStepIdx(visit),
                    phys: PhysLayerIdx(ip as u16),
                    slot: CacheSlotIdx(slot as u16),
                    pass: pass as u8,
                    loop_rel_idx: (pass > 0).then_some(r as u16),
                    is_block_boundary: ip.is_multiple_of(blk),
                    is_loop_restart: pass > 0 && r == 0,
                    captures_prelude: pass == 0 && r == 0,
                    attn_kind: attn_for_phys(ip),
                });
                visit += 1;
            }
        }

        // 3. Postlude: core_end..n_phys
        for ip in lc.core_end..n_phys {
            steps.push(LogicalStep {
                visit: VisitStepIdx(visit),
                phys: PhysLayerIdx(ip as u16),
                slot: CacheSlotIdx(ip as u16),
                pass: 0,
                loop_rel_idx: None,
                is_block_boundary: ip.is_multiple_of(blk),
                is_loop_restart: false,
                captures_prelude: false,
                attn_kind: attn_for_phys(ip),
            });
            visit += 1;
        }

        // Map each CacheSlotIdx -> LayerAttentionKind
        let mut slot_attn_kinds = vec![
            LayerAttentionKind::Sliding {
                window_size: cfg.sliding_window_size,
            };
            n_slots
        ];
        for step in &steps {
            if let Some(entry) = slot_attn_kinds.get_mut(step.slot.as_usize()) {
                *entry = step.attn_kind;
            }
        }

        // Each physical layer at boundary pushes 1 block; since loops reset to prelude_blocks,
        // maximum depth equals the number of blocks in a single non-looped pass (n_phys / blk + 1).
        let max_block_stack_depth = n_phys.div_ceil(blk) + 1;

        Ok(Self {
            steps,
            num_phys_layers: n_phys,
            num_cache_slots: n_slots,
            slot_attn_kinds,
            max_block_stack_depth,
        })
    }

    /// Ordered slice of all logical execution steps.
    #[inline]
    #[must_use]
    pub fn steps(&self) -> &[LogicalStep] {
        &self.steps
    }

    /// Number of physical weight layers.
    #[inline]
    #[must_use]
    pub const fn num_phys_layers(&self) -> usize {
        self.num_phys_layers
    }

    /// Total logical cache slots (KV + SConv).
    #[inline]
    #[must_use]
    pub const fn num_cache_slots(&self) -> usize {
        self.num_cache_slots
    }

    /// Attention regime for each cache slot indexed by [`CacheSlotIdx`].
    #[inline]
    #[must_use]
    pub fn slot_attn_kinds(&self) -> &[LayerAttentionKind] {
        &self.slot_attn_kinds
    }

    /// Number of full-attention logical slots (8 for Inkling-2-Mini).
    #[must_use]
    pub fn num_full_slots(&self) -> usize {
        self.slot_attn_kinds
            .iter()
            .filter(|k| !k.is_sliding())
            .count()
    }

    /// Maximum number of stacked block states held simultaneously in `AttnRes`.
    #[inline]
    #[must_use]
    pub const fn max_block_stack_depth(&self) -> usize {
        self.max_block_stack_depth
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::*;
    use crate::config::LoopConfig;

    fn make_cfg(
        n_phys: usize,
        blk: usize,
        core_s: usize,
        core_e: usize,
        passes: usize,
    ) -> Inkling2TextConfig {
        let local_layer_ids: Vec<usize> = (0..n_phys).filter(|i| (i + 1) % blk != 0).collect();
        Inkling2TextConfig {
            hidden_size: 64,
            num_hidden_layers: n_phys,
            vocab_size: 128,
            unpadded_vocab_size: Some(120),
            model_max_length: 256,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            swa_num_attention_heads: Some(4),
            swa_num_key_value_heads: Some(2),
            swa_head_dim: Some(16),
            d_rel: 16,
            rel_extent: 8,
            sliding_window_size: 6,
            local_layer_ids,
            sconv_kernel_size: 4,
            n_layers_per_attn_res_block: blk,
            attn_res_normalize_values: true,
            use_value_norm_no_gamma: true,
            log_scaling_n_floor: 4,
            log_scaling_alpha: 0.1,
            rms_norm_eps: 1e-6,
            qk_l2_clip_threshold: 22.627_417,
            rel_l2_clip_threshold: 8.0,
            final_logit_softcapping: 30.0,
            n_routed_experts: 8,
            num_experts_per_tok: 2,
            n_shared_experts: 0,
            intermediate_size: 32,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            use_gate_bias: true,
            loop_config: LoopConfig {
                core_start: core_s,
                core_end: core_e,
                num_passes: passes,
                gate_rank: 16,
                is_varloop: false,
            },
        }
    }

    #[test]
    fn test_should_produce_exact_48_slot_inkling2_mini_schedule() {
        let cfg = make_cfg(24, 6, 6, 18, 3);
        let sched = LoopedSchedule::from_config(&cfg).expect("valid schedule");
        assert_eq!(sched.num_cache_slots(), 48);
        assert_eq!(sched.num_full_slots(), 8); // L5 (1) + L11 (3) + L17 (3) + L23 (1)

        // Verify bijection of cache slots 0..48
        let slots: BTreeSet<u16> = sched.steps().iter().map(|s| s.slot.0).collect();
        assert_eq!(slots.len(), 48);
        assert_eq!(*slots.first().expect("first"), 0);
        assert_eq!(*slots.last().expect("last"), 47);

        // Verify exact prelude capture and loop restart positions
        assert!(sched.steps()[6].captures_prelude);
        assert!(sched.steps()[18].is_loop_restart);
        assert_eq!(sched.steps()[18].phys.0, 6);
        assert_eq!(sched.steps()[18].slot.0, 24);
        assert!(sched.steps()[30].is_loop_restart);
        assert_eq!(sched.steps()[30].phys.0, 6);
        assert_eq!(sched.steps()[30].slot.0, 36);
        assert_eq!(sched.steps()[42].phys.0, 18);
        assert_eq!(sched.steps()[42].slot.0, 18);
    }

    proptest! {
        #[test]
        fn prop_cache_slots_are_bijective_and_respect_pass_order(
            blk in 2usize..=6,
            pre_blocks in 1usize..=2,
            core_blocks in 1usize..=3,
            post_blocks in 0usize..=2,
            passes in 2usize..=4,
        ) {
            let core_s = pre_blocks * blk;
            let core_e = core_s + core_blocks * blk;
            let n_phys = core_e + post_blocks * blk;
            let cfg = make_cfg(n_phys, blk, core_s, core_e, passes);
            let sched = LoopedSchedule::from_config(&cfg).expect("valid");
            let expected = n_phys + (passes - 1) * (core_e - core_s);
            prop_assert_eq!(sched.steps().len(), expected);
            let unique_slots: BTreeSet<u16> = sched.steps().iter().map(|s| s.slot.0).collect();
            prop_assert_eq!(unique_slots.len(), expected);
            for (idx, step) in sched.steps().iter().enumerate() {
                prop_assert_eq!(step.visit.as_usize(), idx);
                prop_assert!(step.phys.as_usize() < n_phys);
                prop_assert!(step.slot.as_usize() < expected);
            }
        }
    }
}
