//! Adapter for engines consuming owned masks and speculative rollback.

use crate::{GrammarDriver, GuidanceMatcher, Mask, MaskAction, TokenConstraint};

/// Owned stateful `llguidance` driver implementing [`GrammarDriver`] with optional delayed
/// activation after `</think>` and exact speculative tree rollback (`clade:DES-478` V5-P1).
#[derive(Debug)]
pub struct OwnedGrammarDriver {
    matcher: GuidanceMatcher,
    activate_after: Option<u32>,
    active: bool,
    committed_total: usize,
    activated_at: Option<usize>,
}

impl OwnedGrammarDriver {
    /// Activates immediately or after the specified control token is committed.
    pub fn new(matcher: GuidanceMatcher, activate_after: Option<u32>) -> Self {
        let active = activate_after.is_none();
        Self {
            matcher,
            activate_after,
            active,
            committed_total: 0,
            activated_at: active.then_some(0),
        }
    }
}

impl GrammarDriver for OwnedGrammarDriver {
    fn next_mask(&mut self) -> std::result::Result<MaskAction, String> {
        if !self.active {
            return Ok(MaskAction::Unconstrained);
        }
        match self.matcher.next_mask().map_err(|e| e.to_string())? {
            Mask::Allow(words) => Ok(MaskAction::Bitmask(words.to_vec())),
            Mask::Free => Ok(MaskAction::Unconstrained),
            Mask::Stop => Ok(MaskAction::Stop),
        }
    }

    fn commit_token(&mut self, tok: u32) -> std::result::Result<(), String> {
        if !self.active {
            self.committed_total = self.committed_total.saturating_add(1);
            if Some(tok) == self.activate_after {
                self.active = true;
                self.activated_at = Some(self.committed_total);
            }
            return Ok(());
        }
        self.matcher.commit(tok).map_err(|e| e.to_string())?;
        self.committed_total = self.committed_total.saturating_add(1);
        Ok(())
    }

    fn supports_speculative(&self) -> bool {
        true
    }

    fn rollback(&mut self, num_tokens: usize) -> std::result::Result<(), String> {
        if num_tokens == 0 {
            return Ok(());
        }
        let new_total = self
            .committed_total
            .checked_sub(num_tokens)
            .ok_or_else(|| "rollback exceeds committed token count".to_owned())?;
        if let Some(act_at) = self.activated_at {
            let old_matcher_len = self.committed_total.saturating_sub(act_at);
            let new_matcher_len = new_total.saturating_sub(act_at);
            let to_rb = old_matcher_len.saturating_sub(new_matcher_len);
            if to_rb > 0 {
                self.matcher.rollback(to_rb).map_err(|e| e.to_string())?;
            }
            if new_total < act_at && self.activate_after.is_some() {
                self.active = false;
                self.activated_at = None;
            }
        }
        self.committed_total = new_total;
        Ok(())
    }

    fn compute_ff_tokens(&mut self) -> Vec<u32> {
        if !self.active {
            return Vec::new();
        }
        self.matcher.compute_ff_tokens()
    }
}
