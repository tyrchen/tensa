use crate::engine::{
    dflash2::DraftTreeW8,
    mtp::{GrammarDriver, MaskAction},
};

/// Checks whether `token_id` is permitted by a [`MaskAction`].
pub(super) fn mask_allows_token(mask: &MaskAction, token_id: u32) -> bool {
    match mask {
        MaskAction::Unconstrained => true,
        MaskAction::Stop => false,
        MaskAction::Bitmask(words) => {
            let w = (token_id >> 5) as usize;
            let b = token_id & 31;
            words.get(w).is_some_and(|&word| ((word >> b) & 1) != 0)
        }
    }
}

/// Output of [`collect_tree_grammar_masks`].
pub(super) struct PrunedTreeMasks {
    pub(super) tree: DraftTreeW8,
    pub(super) masks: Vec<Option<Vec<u32>>>,
    pub(super) mask_words: u32,
    pub(super) row_bits: u8,
}

/// DFS-walks `raw_tree` with a speculative-capable [`GrammarDriver`] (`clade:DES-478` V5-P1):
/// - Prunes any drafted child disallowed by its parent node's grammar bitmask.
/// - Collects per-node `u32` bitmasks for all surviving nodes via `commit_token` + `next_mask` +
///   exact `rollback(1)` on unwind so `drv` returns unchanged to the root state.
pub(super) fn collect_tree_grammar_masks<G: GrammarDriver + ?Sized>(
    raw_tree: &DraftTreeW8,
    drv: &mut G,
    root_mask: MaskAction,
) -> std::result::Result<PrunedTreeMasks, String> {
    let n = raw_tree.width();
    let mut keep = vec![false; n];
    let mut raw_masks: Vec<Option<Vec<u32>>> = vec![None; n];
    if n == 0 {
        return Ok(PrunedTreeMasks {
            tree: raw_tree.clone(),
            masks: Vec::new(),
            mask_words: 0,
            row_bits: 0,
        });
    }

    keep[0] = true;
    let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (r, &parent_r) in raw_tree.parent.iter().enumerate().take(n).skip(1) {
        if let Ok(p) = usize::try_from(parent_r)
            && p < n
        {
            children_of[p].push(r);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs<G: GrammarDriver + ?Sized>(
        u: usize,
        u_mask: MaskAction,
        raw_tree: &DraftTreeW8,
        children_of: &[Vec<usize>],
        drv: &mut G,
        keep: &mut [bool],
        raw_masks: &mut [Option<Vec<u32>>],
    ) -> std::result::Result<(), String> {
        let children = &children_of[u];
        if drv.supports_speculative() {
            for &c in children {
                let tok = raw_tree.tokens[c];
                if !mask_allows_token(&u_mask, tok) {
                    continue;
                }
                if drv.commit_token(tok).is_err() {
                    continue;
                }
                let child_mask_res = drv.next_mask();
                let visit_res = match child_mask_res {
                    Ok(MaskAction::Stop) => {
                        // Accepting stop after `tok`: keep `c` as a leaf so verifying `u -> c`
                        // can still accept `tok`, but do not expand children beyond `c`.
                        keep[c] = true;
                        Ok(())
                    }
                    Ok(child_mask) => {
                        keep[c] = true;
                        dfs(c, child_mask, raw_tree, children_of, drv, keep, raw_masks)
                    }
                    Err(e) => Err(e),
                };
                drv.rollback(1)?;
                visit_res?;
            }
        }
        if let MaskAction::Bitmask(words) = u_mask {
            raw_masks[u] = Some(words);
        }
        Ok(())
    }

    dfs(
        0,
        root_mask,
        raw_tree,
        &children_of,
        drv,
        &mut keep,
        &mut raw_masks,
    )?;

    let (pruned, old_to_new) = raw_tree.prune_with_keep(&keep);
    let mut compact_masks: Vec<Option<Vec<u32>>> = vec![None; pruned.width()];
    let mut max_words = 0_u32;
    let mut row_bits = 0_u8;
    for (old_idx, new_opt) in old_to_new.into_iter().enumerate() {
        if let Some(new_idx) = new_opt
            && let Some(words) = raw_masks[old_idx].take()
        {
            max_words = max_words.max(u32::try_from(words.len()).unwrap_or(0));
            if new_idx < 8 {
                row_bits |= 1u8 << new_idx;
            }
            compact_masks[new_idx] = Some(words);
        }
    }
    Ok(PrunedTreeMasks {
        tree: pruned,
        masks: compact_masks,
        mask_words: max_words,
        row_bits,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        DraftTreeW8, GrammarDriver, MaskAction, PrunedTreeMasks, collect_tree_grammar_masks,
    };

    /// Deterministic toy grammar: position 0 allows {1, 2}, after `1` allows {3}, after `2` allows
    /// {4, 5}, after depth 2 stops. Verifies pruning + exact rollback invariance.
    struct ToyTreeGrammar {
        history: Vec<u32>,
    }

    impl GrammarDriver for ToyTreeGrammar {
        fn next_mask(&mut self) -> Result<MaskAction, String> {
            let w = match self.history.as_slice() {
                [] => (1 << 1) | (1 << 2),
                [1] => 1 << 3,
                [2] => (1 << 4) | (1 << 5),
                _ => return Ok(MaskAction::Stop),
            };
            Ok(MaskAction::Bitmask(vec![w]))
        }

        fn commit_token(&mut self, tok: u32) -> Result<(), String> {
            self.history.push(tok);
            Ok(())
        }

        fn supports_speculative(&self) -> bool {
            true
        }

        fn rollback(&mut self, num_tokens: usize) -> Result<(), String> {
            let new_len = self.history.len().saturating_sub(num_tokens);
            self.history.truncate(new_len);
            Ok(())
        }
    }

    #[test]
    fn test_should_prune_illegal_draft_branches_and_restore_grammar_state_on_rollback() {
        // Tree:
        //   0 (root=99)
        //   ├── 1 (tok=1, legal) -> 3 (tok=7, ILLEGAL! pruned)
        //   │                    -> 4 (tok=3, legal)
        //   ├── 2 (tok=8, ILLEGAL! pruned along with its child 5)
        //   │   └── 5 (tok=4)
        //   └── 6 (tok=2, legal) -> 7 (tok=5, legal)
        let raw = DraftTreeW8 {
            tokens: vec![99, 1, 8, 7, 3, 4, 2, 5],
            parent: vec![-1, 0, 0, 1, 1, 2, 0, 6],
            depth: vec![0, 1, 1, 2, 2, 2, 1, 2],
            anc_mask: vec![1, 3, 5, 11, 19, 37, 65, 193],
            path_logprobs: vec![0.0; 8],
        };
        let mut drv = ToyTreeGrammar {
            history: Vec::new(),
        };
        let root_m = drv.next_mask().expect("root mask");
        let PrunedTreeMasks {
            tree: pruned,
            masks,
            mask_words: mw,
            row_bits,
        } = collect_tree_grammar_masks(&raw, &mut drv, root_m).expect("dfs masks");

        // Grammar state MUST be rolled back cleanly to empty root!
        assert!(drv.history.is_empty(), "grammar leaked speculative state");
        // Kept nodes: 0(99), 1(1), 4(3), 6(2), 7(5) -> compacted width 5!
        assert_eq!(pruned.tokens, vec![99, 1, 3, 2, 5]);
        assert_eq!(pruned.parent, vec![-1, 0, 1, 0, 3]);
        assert_eq!(mw, 1);
        // Nodes 0, 1, 3 have active bitmasks; leaves 2 and 4 reached Stop -> no extra bitmask.
        assert_eq!(row_bits, (1 << 0) | (1 << 1) | (1 << 3));
        assert_eq!(masks[0].as_deref(), Some(&[(1 << 1) | (1 << 2)][..]));
        assert_eq!(masks[1].as_deref(), Some(&[1 << 3][..]));
        assert_eq!(masks[3].as_deref(), Some(&[(1 << 4) | (1 << 5)][..]));
    }
}
