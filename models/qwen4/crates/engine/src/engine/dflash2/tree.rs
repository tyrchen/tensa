use std::{cmp::Ordering as CmpOrdering, collections::BinaryHeap};

use tensa_qwen4_backend::{SpecTreeMetaW8, SpecTreeSampleW8};

use super::DFLASH2_MAX_BLOCK;

/// Equal-width (`W <= 8`) best-first speculative draft tree laid out main-path-first
/// (`clade:DES-476` P3, inspired by `mlx-dspark/tree.py`).
///
/// Row `0` is always the verified anchor token (`parent[0] = -1, depth[0] = 0`); rows `1..W`
/// are drafted nodes in DFS preorder with highest-probability children visited first.
#[derive(Debug, Clone)]
pub struct DraftTreeW8 {
    /// Token IDs for each row (`tokens[0] == anchor_tok`, `tokens.len() <= 8`).
    pub tokens: Vec<u32>,
    /// Parent row index per row (`parent[0] = -1`, `0 <= parent[r] < r`).
    pub parent: Vec<i32>,
    /// Depth from root (`depth[0] = 0`, `depth[r] = depth[parent[r]] + 1`).
    pub depth: Vec<u32>,
    /// Ancestor-or-self bitmask (`bit c` set iff `c` lies on root-to-`r` path).
    pub anc_mask: Vec<u32>,
    /// Cumulative path log-probability for each row (`path_logprobs[0] = 0.0`, `<= 0.0`).
    pub path_logprobs: Vec<f32>,
}

impl DraftTreeW8 {
    /// Total verify width (`1` anchor + drafted nodes, `<= 8`).
    #[must_use]
    pub fn width(&self) -> usize {
        self.tokens.len()
    }

    /// Number of drafted nodes (`width() - 1`).
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }

    /// Builds a linear chain [`DraftTreeW8`] from `root_tok` followed by `chain[0..k]` (`k <= 7`,
    /// `clade:DES-478` V5-P1 — used for Jump-Forward fast-forward drafts and unified
    /// grammar/penalty tree verification).
    #[must_use]
    pub fn from_chain(root_tok: u32, chain: &[u32]) -> Self {
        let take = chain.len().min(DFLASH2_MAX_BLOCK - 1);
        let width = 1 + take;
        let mut tokens = Vec::with_capacity(width);
        let mut parent = Vec::with_capacity(width);
        let mut depth = Vec::with_capacity(width);
        let mut anc_mask = Vec::with_capacity(width);
        let mut path_logprobs = Vec::with_capacity(width);
        tokens.push(root_tok);
        parent.push(-1);
        depth.push(0);
        anc_mask.push(1);
        path_logprobs.push(0.0);
        for (i, &tok) in chain.iter().take(take).enumerate() {
            let idx = i + 1;
            tokens.push(tok);
            parent.push(i as i32);
            depth.push(idx as u32);
            anc_mask.push(anc_mask[i] | (1u32 << idx));
            path_logprobs.push(0.0);
        }
        Self {
            tokens,
            parent,
            depth,
            anc_mask,
            path_logprobs,
        }
    }

    /// Compacts the tree keeping only nodes where `keep[r]` is `true` and their ancestors are kept
    /// (root `0` is always kept). Returns `(pruned_tree, old_to_new_index)` where removed nodes
    /// map to `None`.
    #[must_use]
    pub fn prune_with_keep(&self, keep: &[bool]) -> (Self, Vec<Option<usize>>) {
        let n = self.tokens.len();
        let mut old_to_new: Vec<Option<usize>> = vec![None; n];
        let mut tokens = Vec::with_capacity(n);
        let mut parent = Vec::with_capacity(n);
        let mut depth = Vec::with_capacity(n);
        let mut anc_mask = Vec::with_capacity(n);
        let mut path_logprobs = Vec::with_capacity(n);

        if n == 0 {
            return (
                Self {
                    tokens,
                    parent,
                    depth,
                    anc_mask,
                    path_logprobs,
                },
                old_to_new,
            );
        }
        old_to_new[0] = Some(0);
        tokens.push(self.tokens[0]);
        parent.push(-1);
        depth.push(0);
        anc_mask.push(1);
        path_logprobs.push(self.path_logprobs.first().copied().unwrap_or(0.0));

        for r in 1..n {
            if !keep.get(r).copied().unwrap_or(false) {
                continue;
            }
            let old_p = self.parent[r];
            let Some(new_p) = usize::try_from(old_p)
                .ok()
                .and_then(|p| old_to_new.get(p).copied().flatten())
            else {
                continue;
            };
            let new_idx = tokens.len();
            old_to_new[r] = Some(new_idx);
            tokens.push(self.tokens[r]);
            parent.push(new_p as i32);
            depth.push(depth[new_p] + 1);
            anc_mask.push(anc_mask[new_p] | (1u32 << new_idx));
            path_logprobs.push(self.path_logprobs.get(r).copied().unwrap_or(0.0));
        }

        (
            Self {
                tokens,
                parent,
                depth,
                anc_mask,
                path_logprobs,
            },
            old_to_new,
        )
    }

    /// Returns `true` when the tree is a single linear chain in row order (`parent[r] == r - 1`),
    /// allowing the caller to execute the zero-overhead chain verify path!
    #[must_use]
    pub fn is_chain(&self) -> bool {
        (1..self.tokens.len()).all(|r| self.parent[r] == (r as i32) - 1)
    }

    /// Converts tree geometry into GPU uniform metadata [`SpecTreeMetaW8`].
    #[must_use]
    pub fn to_meta(&self) -> SpecTreeMetaW8 {
        let mut meta = SpecTreeMetaW8 {
            width: self.tokens.len() as u32,
            accepted_len: 1,
            parent: [-1; 8],
            depth: [0; 8],
            anc_mask: [0; 8],
            accepted_rows: [0, 1, 2, 3, 4, 5, 6, 7],
        };
        for r in 0..self.tokens.len().min(8) {
            meta.parent[r] = self.parent[r];
            meta.depth[r] = self.depth[r];
            meta.anc_mask[r] = self.anc_mask[r];
        }
        meta
    }

    /// Converts tree parent-child structure into GPU uniform [`SpecTreeSampleW8`] for lossless
    /// stochastic multi-branch set verification (`clade:DES-477` V4-P2).
    #[must_use]
    pub fn to_sample_w8(&self, v: u32, use_vocab_map: bool, stage_salt: u32) -> SpecTreeSampleW8 {
        let width = self.tokens.len().min(8);
        let mut s = SpecTreeSampleW8 {
            width: width as u32,
            v,
            use_vocab_map: u32::from(use_vocab_map),
            stage_salt,
            child_count: [0; 8],
            child_toks: [[u32::MAX; 8]; 8],
        };
        for r in 1..width {
            let p = self.parent[r];
            if p >= 0 && (p as usize) < width {
                let pu = p as usize;
                let idx = s.child_count[pu] as usize;
                if idx < 7 {
                    s.child_toks[pu][idx] = self.tokens[r];
                    s.child_count[pu] = (idx + 1) as u32;
                }
            }
        }
        s
    }

    /// Returns a commit [`SpecTreeMetaW8`] populated with `accepted_rows` (plus whether side-branch
    /// QSA KV compaction is required).
    #[must_use]
    pub fn commit_meta(&self, accepted_rows: &[u32]) -> (SpecTreeMetaW8, bool) {
        let mut meta = self.to_meta();
        let len = accepted_rows.len().min(8);
        meta.accepted_len = len as u32;
        let mut needs_compact = false;
        for (i, &r) in accepted_rows.iter().take(len).enumerate() {
            meta.accepted_rows[i] = r;
            if r != (i as u32) {
                needs_compact = true;
            }
        }
        (meta, needs_compact)
    }

    /// Lossless greedy tree walk: starting from root `0`, follows the child matching
    /// `target_preds[cur]` until none matches; returns `(accepted_rows, bonus_tok)`.
    #[must_use]
    pub fn walk(&self, target_preds: &[u32]) -> (Vec<u32>, u32) {
        let mut cur = 0_usize;
        let mut path = Vec::with_capacity(self.tokens.len());
        path.push(0_u32);
        loop {
            let want = target_preds[cur];
            let next_child = (cur + 1..self.tokens.len())
                .find(|&c| self.parent[c] == (cur as i32) && self.tokens[c] == want);
            match next_child {
                Some(c) => {
                    path.push(c as u32);
                    cur = c;
                }
                None => return (path, want),
            }
        }
    }
}

/// Result of one DFlash2 draft proposal step: either a zero-overhead linear chain or a branching
/// equal-width `W <= 8` best-first tree.
#[derive(Debug, Clone)]
pub enum DraftProposal {
    /// Linear draft chain (`proposed[0..k]` following `anchor_tok`).
    Chain(Vec<u32>),
    /// Branching equal-width `W <= 8` best-first tree (`!tree.is_chain()`).
    Tree(DraftTreeW8),
}

#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    score: f32,
    seq: u32,
    parent_row: usize,
    cand_idx: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.seq == other.seq
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Builds a best-first top-`n_nodes` tree over the `[slots, 16, 16]` log-probability lattice
/// (`cand_ids[slots * 16]`, `logprobs[(slot * 16 + parent_cand) * 16 + cand]`), then re-lays rows
/// in main-path-first DFS preorder so main-chain accepts commit with O(1) zero-copy KV trim!
#[must_use]
pub fn build_best_first_tree_w8(
    anchor: u32,
    cand_ids: &[u32],
    logprobs: &[f32],
    slots: usize,
    k: usize,
    n_nodes: usize,
) -> DraftTreeW8 {
    let k_lim = k.min(16);
    let cap_nodes = n_nodes.min(DFLASH2_MAX_BLOCK - 1);
    let mut raw_tokens = Vec::with_capacity(cap_nodes + 1);
    let mut raw_parent = Vec::with_capacity(cap_nodes + 1);
    let mut raw_depth = Vec::with_capacity(cap_nodes + 1);
    let mut raw_lp = Vec::with_capacity(cap_nodes + 1);

    raw_tokens.push(anchor);
    raw_parent.push(-1_i32);
    raw_depth.push(0_u32);
    raw_lp.push(0.0_f32);

    let mut heap = BinaryHeap::new();
    let mut seq = 0_u32;
    if slots > 0 {
        for (c, &lp) in logprobs.iter().enumerate().take(k_lim) {
            if lp > -1e20 {
                heap.push(HeapEntry {
                    score: lp,
                    seq,
                    parent_row: 0,
                    cand_idx: c,
                });
                seq += 1;
            }
        }
    }

    while let Some(top) = heap.pop() {
        if raw_tokens.len() > cap_nodes {
            break;
        }
        let d = (raw_depth[top.parent_row] as usize) + 1;
        let tok = cand_ids[(d - 1) * 16 + top.cand_idx];
        // Guarantee sibling token distinctness so `walk()` is unambiguous.
        let dup_sibling = (1..raw_tokens.len())
            .any(|r| raw_parent[r] == (top.parent_row as i32) && raw_tokens[r] == tok);
        if dup_sibling {
            continue;
        }
        let row = raw_tokens.len();
        raw_tokens.push(tok);
        raw_parent.push(top.parent_row as i32);
        raw_depth.push(d as u32);
        raw_lp.push(top.score);

        if d < slots {
            let row_base = (d * 16 + top.cand_idx) * 16;
            for c2 in 0..k_lim {
                let edge_lp = logprobs[row_base + c2];
                if edge_lp > -1e20 {
                    heap.push(HeapEntry {
                        score: top.score + edge_lp,
                        seq,
                        parent_row: row,
                        cand_idx: c2,
                    });
                    seq += 1;
                }
            }
        }
    }

    main_path_first_relayout(&raw_tokens, &raw_parent, &raw_lp)
}

fn main_path_first_relayout(tokens: &[u32], parent: &[i32], path_lps: &[f32]) -> DraftTreeW8 {
    let n = tokens.len();
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n];
    for r in 1..n {
        kids[parent[r] as usize].push(r); // already pushed in descending best-first score order!
    }
    let mut order = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(n);
    stack.push(0_usize);
    while let Some(r) = stack.pop() {
        order.push(r);
        for &ch in kids[r].iter().rev() {
            stack.push(ch);
        }
    }
    let mut new_of = vec![0_usize; n];
    for (new_r, &old_r) in order.iter().enumerate() {
        new_of[old_r] = new_r;
    }

    let mut out_tokens = Vec::with_capacity(n);
    let mut out_parent = Vec::with_capacity(n);
    let mut out_depth = Vec::with_capacity(n);
    let mut out_anc = Vec::with_capacity(n);
    let mut out_lps = Vec::with_capacity(n);
    for (new_r, &old_r) in order.iter().enumerate() {
        out_tokens.push(tokens[old_r]);
        out_lps.push(path_lps[old_r]);
        if new_r == 0 {
            out_parent.push(-1_i32);
            out_depth.push(0_u32);
            out_anc.push(1_u32);
        } else {
            let p_new = new_of[parent[old_r] as usize];
            out_parent.push(p_new as i32);
            out_depth.push(out_depth[p_new] + 1);
            out_anc.push(out_anc[p_new] | (1_u32 << new_r));
        }
    }
    DraftTreeW8 {
        tokens: out_tokens,
        parent: out_parent,
        depth: out_depth,
        anc_mask: out_anc,
        path_logprobs: out_lps,
    }
}
