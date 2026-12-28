//! Static Liveness-Aware Buffer Planner for zero-fragmentation single-GPU execution
//! (`clade:DES-497`, M2-PR2).
//!
//! Computes exact `[def_stage, last_use_stage]` live intervals across a [`FusionPlan`] and packs
//! non-overlapping intermediate tensors into a single 256-byte-aligned static arena offset map.
#![forbid(unsafe_code)]

use std::collections::HashMap;

use tensa_core::ARENA_ALIGN;

use crate::{
    fusion::{FusedStage, FusionPlan},
    ir::NodeId,
};

/// Live interval and static arena offset assignment for one intermediate tensor node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferSlot {
    /// Intermediate node ID.
    pub node: NodeId,
    /// Stage index where this tensor is produced.
    pub def_stage: usize,
    /// Last stage index where this tensor is read (or `stages.len()` if a graph output).
    pub last_use_stage: usize,
    /// Byte offset inside the static arena (256B aligned).
    pub offset_bytes: usize,
    /// Rounded byte size (256B aligned).
    pub size_bytes: usize,
}

/// Complete static arena layout produced by [`MemoryPlanner::plan`].
#[derive(Debug, Clone)]
pub struct LivenessPlan {
    /// Assigned arena slots indexed by [`NodeId`].
    pub slots: HashMap<NodeId, BufferSlot>,
    /// Total static arena bytes needed after interval reuse (256B aligned).
    pub arena_bytes: usize,
    /// Naive total bytes if every intermediate allocated its own independent buffer.
    pub naive_bytes: usize,
}

impl LivenessPlan {
    /// Memory compression ratio `naive_bytes / arena_bytes` (`>= 1.0`).
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        if self.arena_bytes == 0 {
            1.0
        } else {
            (self.naive_bytes as f64) / (self.arena_bytes as f64)
        }
    }

    /// Verifies that no two simultaneously live tensors overlap in `[offset, offset + size)`.
    #[must_use]
    pub fn verify_no_overlap(&self) -> bool {
        let slots: Vec<&BufferSlot> = self.slots.values().collect();
        for i in 0..slots.len() {
            for j in (i + 1)..slots.len() {
                let a = slots[i];
                let b = slots[j];
                let time_overlap =
                    a.def_stage <= b.last_use_stage && b.def_stage <= a.last_use_stage;
                if time_overlap {
                    let a_end = a.offset_bytes + a.size_bytes;
                    let b_end = b.offset_bytes + b.size_bytes;
                    let mem_overlap = a.offset_bytes < b_end && b.offset_bytes < a_end;
                    if mem_overlap {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Liveness-aware static offset allocator for [`FusionPlan`] intermediate buffers.
#[derive(Debug, Default, Clone, Copy)]
pub struct MemoryPlanner;

impl MemoryPlanner {
    /// Plans minimal non-overlapping 256B-aligned offsets for all stage outputs in `plan` given
    /// `node_byte_sizes` (byte size of each materialized node).
    #[must_use]
    pub fn plan(plan: &FusionPlan, node_byte_sizes: &HashMap<NodeId, usize>) -> LivenessPlan {
        Self::plan_inner(plan, node_byte_sizes, false)
    }

    /// Plans minimal non-overlapping 256B-aligned arena offsets exclusively for `Fused` stage
    /// outputs (skipping `Matmul`/`SoftmaxLast` outputs allocated outside the static fused arena,
    /// while still extending upstream fused `last_use` intervals across them).
    #[must_use]
    pub fn plan_fused_only(
        plan: &FusionPlan,
        node_byte_sizes: &HashMap<NodeId, usize>,
    ) -> LivenessPlan {
        Self::plan_inner(plan, node_byte_sizes, true)
    }

    fn plan_inner(
        plan: &FusionPlan,
        node_byte_sizes: &HashMap<NodeId, usize>,
        fused_only: bool,
    ) -> LivenessPlan {
        let num_stages = plan.stages.len();
        let mut def_stage: HashMap<NodeId, usize> = HashMap::new();
        let mut last_use: HashMap<NodeId, usize> = HashMap::new();

        for (stage_idx, stage) in plan.stages.iter().enumerate() {
            let (out_opt, inputs): (Option<NodeId>, Vec<NodeId>) = match stage {
                FusedStage::Fused(spec) => (Some(spec.output_node), spec.external_inputs.clone()),
                FusedStage::Matmul {
                    output, lhs, rhs, ..
                } => (
                    if fused_only { None } else { Some(*output) },
                    vec![*lhs, *rhs],
                ),
                FusedStage::SoftmaxLast { output, input, .. } => {
                    (if fused_only { None } else { Some(*output) }, vec![*input])
                }
            };
            if let Some(out_id) = out_opt {
                def_stage.insert(out_id, stage_idx);
                last_use.entry(out_id).or_insert(stage_idx);
            }
            for inp in inputs {
                if def_stage.contains_key(&inp) {
                    let entry = last_use.entry(inp).or_insert(stage_idx);
                    *entry = (*entry).max(stage_idx);
                }
            }
        }

        // Graph outputs remain live past the final stage.
        for &out_id in &plan.outputs {
            if def_stage.contains_key(&out_id) {
                last_use.insert(out_id, num_stages);
            }
        }

        // Build intervals sorted by size descending (largest-first greedy coloring minimizes
        // high-water mark on deep chains and skip-connection DAGs).
        let mut intervals: Vec<(NodeId, usize, usize, usize)> = def_stage
            .iter()
            .map(|(&nid, &def)| {
                let lu = *last_use.get(&nid).unwrap_or(&def);
                let raw = *node_byte_sizes.get(&nid).unwrap_or(&ARENA_ALIGN);
                let aligned = raw.max(ARENA_ALIGN).next_multiple_of(ARENA_ALIGN);
                (nid, def, lu, aligned)
            })
            .collect();
        intervals.sort_by(|a, b| b.3.cmp(&a.3).then_with(|| a.1.cmp(&b.1)));

        let mut slots: HashMap<NodeId, BufferSlot> = HashMap::with_capacity(intervals.len());
        let mut placed: Vec<BufferSlot> = Vec::with_capacity(intervals.len());
        let mut arena_bytes = 0_usize;
        let mut naive_bytes = 0_usize;

        for (nid, def, lu, size_bytes) in intervals {
            naive_bytes = naive_bytes.saturating_add(size_bytes);
            // Collect occupied memory ranges from already-placed intervals that overlap in time.
            let mut busy: Vec<(usize, usize)> = placed
                .iter()
                .filter(|p| def <= p.last_use_stage && p.def_stage <= lu)
                .map(|p| (p.offset_bytes, p.offset_bytes + p.size_bytes))
                .collect();
            busy.sort_unstable_by_key(|&(start, _)| start);

            let mut candidate = 0_usize;
            for (b_start, b_end) in busy {
                if candidate + size_bytes <= b_start {
                    break;
                }
                if b_end > candidate {
                    candidate = b_end.next_multiple_of(ARENA_ALIGN);
                }
            }

            let slot = BufferSlot {
                node: nid,
                def_stage: def,
                last_use_stage: lu,
                offset_bytes: candidate,
                size_bytes,
            };
            arena_bytes = arena_bytes.max(candidate + size_bytes);
            placed.push(slot);
            slots.insert(nid, slot);
        }

        LivenessPlan {
            slots,
            arena_bytes,
            naive_bytes,
        }
    }
}
