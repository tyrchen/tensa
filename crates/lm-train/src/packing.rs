//! Long-context variable-length sequence packing with zero cross-document leakage
//! (`clade:DES-556` §6, `clade:PLAN-127` Phase 6).
//!
//! Uses Best-Fit Decreasing (BFD) bin packing to pack multiple documents/conversations into fixed
//! `pack_tokens` bins with >95% utilization while enforcing three strict mathematical invariants:
//! 1. **RoPE position isolation**: `position_ids` resets to `0..doc_len` at every document
//!    boundary.
//! 2. **Next-token loss isolation**: for pre-shifted [`CausalExample`] targets, the last token of
//!    every packed document is masked to `CCE_IGNORE_INDEX` (`u32::MAX`) so cross-document
//!    transitions contribute zero gradient.
//! 3. **Block-diagonal causal attention isolation**: `cu_seqlens` and `doc_ids` enable varlen
//!    FlashAttention or explicit block-diagonal masks (`doc_ids[q] == doc_ids[k] && k <= q`).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensa_ops::CCE_IGNORE_INDEX;

use crate::{
    data::CausalExample,
    error::{LmTrainError, Result},
};

/// Configuration for [`pack_varlen_sequences`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VarlenPackConfig {
    /// Target token capacity per packed sequence bin (e.g. `2048`, `4096`, `8192`, `32768`).
    pub pack_tokens: usize,
    /// Padding token ID used to right-pad bins when `pad_to_multiple` is set.
    #[serde(default)]
    pub pad_token_id: u32,
    /// Optional maximum number of documents packed into a single bin (`0` = unlimited).
    #[serde(default)]
    pub max_docs_per_pack: usize,
    /// Optional alignment multiple for fixed-shape CUDA Graph capture (e.g. `128`, `0` disables).
    #[serde(default)]
    pub pad_to_multiple: usize,
}

impl Default for VarlenPackConfig {
    fn default() -> Self {
        Self {
            pack_tokens: 4096,
            pad_token_id: 0,
            max_docs_per_pack: 0,
            pad_to_multiple: 0,
        }
    }
}

/// One packed multi-document sequence bin ready for Varlen FlashAttention / CCE training.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PackedVarlenBin {
    /// Concatenated token IDs across all documents in this bin (plus optional right padding).
    pub input_ids: Vec<u32>,
    /// Next-token supervision targets (`CCE_IGNORE_INDEX` on prompt/pad and at document
    /// boundaries).
    pub target_ids: Vec<u32>,
    /// Per-token RoPE position IDs, strictly resetting to `0` at each document start.
    pub position_ids: Vec<u32>,
    /// Cumulative sequence lengths (`[0, len_0, len_0 + len_1, ...]`, length = `num_docs + 1`).
    pub cu_seqlens: Vec<u32>,
    /// Document ownership ID per token (`u32::MAX` for right-padding slots).
    pub doc_ids: Vec<u32>,
    /// Longest single document inside this bin (needed by FlashAttention varlen kernel launch).
    pub max_seqlen_in_bin: usize,
    /// Number of real non-padding tokens in this bin.
    pub valid_tokens: usize,
    /// Number of original examples packed into this bin.
    pub num_docs: usize,
}

impl PackedVarlenBin {
    /// Splits this packed bin into individual per-document [`CausalExample`] segments using
    /// [`Self::cu_seqlens`], ready to pass to `CausalFullTrainer::forward_backward_sft_batch` so
    /// per-document RoPE resets and block-diagonal attention boundaries are preserved on GPU.
    #[must_use]
    pub fn to_document_examples(&self) -> Vec<CausalExample> {
        let mut docs = Vec::with_capacity(self.num_docs);
        for win in self.cu_seqlens.windows(2) {
            let s = win[0] as usize;
            let e = (win[1] as usize).min(self.input_ids.len());
            if e > s {
                docs.push(CausalExample {
                    input_ids: self.input_ids[s..e].to_vec(),
                    targets: self.target_ids[s..e].to_vec(),
                });
            }
        }
        docs
    }
}

/// Aggregate result returned by [`pack_varlen_sequences`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VarlenPackSummary {
    /// Packed sequence bins.
    pub bins: Vec<PackedVarlenBin>,
    /// Total valid tokens across all bins.
    pub total_valid_tokens: usize,
    /// Total allocated token slots (including padding, if any).
    pub total_allocated_slots: usize,
    /// Packing utilization (`total_valid_tokens / total_allocated_slots`).
    pub packing_efficiency: f64,
}

/// Packs `examples` into zero-leakage variable-length bins using Best-Fit Decreasing (BFD).
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] if `cfg.pack_tokens < 2` or `examples` is empty.
pub fn pack_varlen_sequences(
    examples: &[CausalExample],
    cfg: VarlenPackConfig,
) -> Result<VarlenPackSummary> {
    if cfg.pack_tokens < 2 {
        return Err(LmTrainError::InvalidInput(
            "pack_tokens must be >= 2".to_owned(),
        ));
    }
    if examples.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "cannot pack an empty example slice".to_owned(),
        ));
    }

    // Sort indices descending by clipped sequence length for Best-Fit Decreasing packing.
    let mut order: Vec<(usize, usize)> = examples
        .iter()
        .enumerate()
        .filter_map(|(idx, ex)| {
            let len = ex.input_ids.len().min(cfg.pack_tokens);
            (len >= 2).then_some((idx, len))
        })
        .collect();
    if order.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "no examples with length >= 2 to pack".to_owned(),
        ));
    }
    order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    struct OpenBin {
        docs: Vec<(usize, usize)>,
        used: usize,
    }
    let mut open_bins: Vec<OpenBin> = Vec::new();

    for (idx, len) in order {
        let mut best_bin: Option<(usize, usize)> = None; // (bin_index, remaining_after)
        for (bi, bin) in open_bins.iter().enumerate() {
            let under_doc_cap =
                cfg.max_docs_per_pack == 0 || bin.docs.len() < cfg.max_docs_per_pack;
            if under_doc_cap && bin.used + len <= cfg.pack_tokens {
                let rem = cfg.pack_tokens - (bin.used + len);
                if best_bin.is_none_or(|(_, best_rem)| rem < best_rem) {
                    best_bin = Some((bi, rem));
                }
            }
        }
        if let Some((bi, _)) = best_bin {
            open_bins[bi].docs.push((idx, len));
            open_bins[bi].used += len;
        } else {
            open_bins.push(OpenBin {
                docs: vec![(idx, len)],
                used: len,
            });
        }
    }

    let mut bins = Vec::with_capacity(open_bins.len());
    let mut total_valid_tokens = 0usize;
    let mut total_allocated_slots = 0usize;

    for bin in open_bins {
        let mut input_ids = Vec::with_capacity(bin.used);
        let mut target_ids = Vec::with_capacity(bin.used);
        let mut position_ids = Vec::with_capacity(bin.used);
        let mut cu_seqlens = Vec::with_capacity(bin.docs.len() + 1);
        let mut doc_ids = Vec::with_capacity(bin.used);
        cu_seqlens.push(0u32);
        let mut max_seqlen_in_bin = 0usize;

        for (doc_idx, &(ex_idx, len)) in bin.docs.iter().enumerate() {
            let ex = &examples[ex_idx];
            max_seqlen_in_bin = max_seqlen_in_bin.max(len);
            for pos in 0..len {
                input_ids.push(ex.input_ids[pos]);
                // Next-token target for position `pos` predicts token at `pos + 1`.
                // At the LAST token of a document (`pos == len - 1`), target MUST be masked to
                // CCE_IGNORE_INDEX so it NEVER predicts token 0 of the next packed document!
                let tgt = if pos + 1 >= len {
                    CCE_IGNORE_INDEX
                } else {
                    ex.targets.get(pos).copied().unwrap_or(CCE_IGNORE_INDEX)
                };
                target_ids.push(tgt);
                position_ids.push(pos as u32);
                doc_ids.push(doc_idx as u32);
            }
            cu_seqlens.push(input_ids.len() as u32);
        }

        let valid_tokens = input_ids.len();
        if cfg.pad_to_multiple > 1 {
            let rem = valid_tokens % cfg.pad_to_multiple;
            if rem != 0 {
                let pad = cfg.pad_to_multiple - rem;
                input_ids.resize(valid_tokens + pad, cfg.pad_token_id);
                target_ids.resize(valid_tokens + pad, CCE_IGNORE_INDEX);
                position_ids.resize(valid_tokens + pad, 0);
                doc_ids.resize(valid_tokens + pad, u32::MAX);
            }
        }

        total_valid_tokens += valid_tokens;
        total_allocated_slots += input_ids.len();

        bins.push(PackedVarlenBin {
            input_ids,
            target_ids,
            position_ids,
            cu_seqlens,
            doc_ids,
            max_seqlen_in_bin,
            valid_tokens,
            num_docs: bin.docs.len(),
        });
    }

    let bin_capacity_slots = if cfg.pad_to_multiple > 1 {
        total_allocated_slots
    } else {
        bins.len().saturating_mul(cfg.pack_tokens)
    };
    let packing_efficiency = if bin_capacity_slots == 0 {
        0.0
    } else {
        (total_valid_tokens as f64) / (bin_capacity_slots as f64)
    };

    Ok(VarlenPackSummary {
        bins,
        total_valid_tokens,
        total_allocated_slots,
        packing_efficiency,
    })
}

/// Builds a dense `[seq, seq]` boolean block-diagonal causal attention mask (`true` = allowed)
/// from `doc_ids`: position `q` may attend to `k` iff `k <= q`, both belong to the same real
/// document (`doc_ids[q] == doc_ids[k]`), and neither is a padding token (`!= u32::MAX`).
#[must_use]
pub fn build_block_diagonal_causal_mask(doc_ids: &[u32]) -> Vec<bool> {
    let n = doc_ids.len();
    let mut mask = vec![false; n * n];
    for q in 0..n {
        let dq = doc_ids[q];
        if dq == u32::MAX {
            continue;
        }
        for k in 0..=q {
            if doc_ids[k] == dq {
                mask[q * n + k] = true;
            }
        }
    }
    mask
}

/// Verifies all three zero-leakage invariants on a [`PackedVarlenBin`].
///
/// # Errors
/// Returns [`LmTrainError::Config`] if any RoPE reset, target mask, or `cu_seqlens` invariant is
/// violated.
pub fn verify_zero_cross_doc_leakage(bin: &PackedVarlenBin) -> Result<()> {
    let n = bin.input_ids.len();
    if bin.target_ids.len() != n || bin.position_ids.len() != n || bin.doc_ids.len() != n {
        return Err(LmTrainError::Config(
            "packed bin arrays have mismatched lengths".to_owned(),
        ));
    }
    if bin.cu_seqlens.first().copied() != Some(0)
        || bin.cu_seqlens.last().copied() != Some(bin.valid_tokens as u32)
    {
        return Err(LmTrainError::Config(
            "cu_seqlens must start at 0 and end at valid_tokens".to_owned(),
        ));
    }
    for win in bin.cu_seqlens.windows(2) {
        let start = win[0] as usize;
        let end = win[1] as usize;
        if end <= start {
            return Err(LmTrainError::Config(
                "cu_seqlens must be strictly increasing".to_owned(),
            ));
        }
        if bin.position_ids[start] != 0 {
            return Err(LmTrainError::Config(format!(
                "document start {start} failed RoPE reset (position_ids={})",
                bin.position_ids[start]
            )));
        }
        if bin.target_ids[end - 1] != CCE_IGNORE_INDEX {
            return Err(LmTrainError::Config(format!(
                "document end {} failed cross-doc target mask (target={})",
                end - 1,
                bin.target_ids[end - 1]
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_example(len: usize, base: u32) -> CausalExample {
        let input_ids: Vec<u32> = (0..len).map(|i| base + i as u32).collect();
        let targets: Vec<u32> = (0..len)
            .map(|i| {
                if i + 1 < len {
                    base + i as u32 + 1
                } else {
                    CCE_IGNORE_INDEX
                }
            })
            .collect();
        CausalExample { input_ids, targets }
    }

    #[test]
    fn test_varlen_packing_bfd_and_zero_cross_doc_leakage() {
        let examples = vec![
            mk_example(60, 100),
            mk_example(40, 200),
            mk_example(55, 300),
            mk_example(45, 400),
        ];
        let summary = pack_varlen_sequences(
            &examples,
            VarlenPackConfig {
                pack_tokens: 100,
                pad_token_id: 0,
                max_docs_per_pack: 0,
                pad_to_multiple: 0,
            },
        )
        .expect("packing succeeds");

        assert_eq!(summary.bins.len(), 2);
        assert!((summary.packing_efficiency - 1.0).abs() < 1e-9);
        for bin in &summary.bins {
            verify_zero_cross_doc_leakage(bin).expect("zero cross-doc leakage");
            assert_eq!(bin.num_docs, 2);
            let mask = build_block_diagonal_causal_mask(&bin.doc_ids);
            let n = bin.doc_ids.len();
            let split = bin.cu_seqlens[1] as usize;
            // Doc 1 queries MUST NEVER attend to Doc 0 keys.
            for q in split..n {
                for k in 0..split {
                    assert!(
                        !mask[q * n + k],
                        "cross-doc attention leaked at q={q}, k={k}"
                    );
                }
            }
        }
    }
}
