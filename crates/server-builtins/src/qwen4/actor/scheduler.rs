//! Multi-agent admission scheduling (`wait_for_leader` fan-out dedup + short-prompt priority
//! scheduling with fairness caps) and offline governance benchmark (`clade:DES-477` V4-P6).
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use tensa_qwen4::core::SamplingParams;
use tokio::sync::mpsc;

use super::{
    ContextOpError, GenerateCommand, MAX_CONSECUTIVE_SHORT_ADMITS,
    SHORT_PROMPT_PRIORITY_MAX_TOKENS, WAIT_FOR_LEADER_MIN_PREFIX, WAIT_FOR_LEADER_MIN_SAVINGS,
    prefix::{PrefixCache, PrefixKind},
};
use crate::qwen4::metrics::ServerMetrics;

/// Computes the exact shared prefix length between two token slices.
pub(super) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Returns `true` when `candidate` should wait for an active prefilling leader sharing a long
/// uncached prefix (`>= WAIT_FOR_LEADER_MIN_PREFIX`), avoiding duplicate multi-thousand-token
/// fan-out prefills (`clade:DES-476` P5).
pub(super) fn should_wait_for_leader(
    candidate: &[u32],
    active_prefill_prompts: &[&[u32]],
    prefix_cache_hit_len: usize,
) -> bool {
    if candidate.len() < WAIT_FOR_LEADER_MIN_PREFIX {
        return false;
    }
    let min_needed = prefix_cache_hit_len
        .saturating_add(WAIT_FOR_LEADER_MIN_SAVINGS)
        .max(WAIT_FOR_LEADER_MIN_PREFIX);
    active_prefill_prompts
        .iter()
        .any(|leader| common_prefix_len(candidate, leader) >= min_needed)
}

/// Admission decision produced by [`select_next_admissible_with_stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct AdmitDecision {
    /// Selected `(pending_index, is_short)` when an admissible request exists.
    pub(super) pick: Option<(usize, bool)>,
    /// `true` when at least one follower was deferred behind an active prefilling leader.
    pub(super) deferred_follower: bool,
    /// `true` when a short interactive prompt jumped ahead of a waiting long prompt.
    pub(super) prioritized_short: bool,
}

/// Selects the next admissible request index from `pending_gens` combining:
/// 1. `wait_for_leader` fan-out deduplication (skips followers whose leader is actively prefilling
///    their shared `>= 1024`-token prefix without head-of-line blocking unrelated requests), and
/// 2. Short-prompt priority scheduling (`<= 512` uncached tokens jump ahead of long prefills, with
///    a fairness cap of `MAX_CONSECUTIVE_SHORT_ADMITS` so long prompts never starve).
pub(super) fn select_next_admissible_with_stats<V>(
    pending: &VecDeque<GenerateCommand>,
    active_prefill_prompts: &[&[u32]],
    prefix_cache: &PrefixCache<V>,
    consecutive_short_admits: usize,
) -> AdmitDecision {
    let mut first_admissible: Option<(usize, bool)> = None;
    let mut first_long: Option<usize> = None;
    let mut deferred_follower = false;
    let mut saw_waiting_long = false;
    let prefer_short = consecutive_short_admits < MAX_CONSECUTIVE_SHORT_ADMITS;

    for (idx, req) in pending.iter().enumerate() {
        if req.cancel.load(Ordering::Relaxed) {
            return AdmitDecision {
                pick: Some((idx, true)),
                deferred_follower,
                prioritized_short: false,
            };
        }
        let hit_len = if req.base_state_id.is_none() {
            prefix_cache.longest_match_len_mm(&req.prompt_ids, &req.image_spans)
        } else {
            0
        };
        if req.base_state_id.is_none()
            && should_wait_for_leader(&req.prompt_ids, active_prefill_prompts, hit_len)
        {
            deferred_follower = true;
            continue;
        }
        let uncached_len = req.prompt_ids.len().saturating_sub(hit_len);
        let is_short = uncached_len <= SHORT_PROMPT_PRIORITY_MAX_TOKENS;
        if prefer_short && is_short {
            return AdmitDecision {
                pick: Some((idx, true)),
                deferred_follower,
                prioritized_short: saw_waiting_long,
            };
        }
        if !is_short {
            saw_waiting_long = true;
        }
        if !prefer_short && !is_short && first_long.is_none() {
            first_long = Some(idx);
        }
        if first_admissible.is_none() {
            first_admissible = Some((idx, is_short));
        }
    }

    if !prefer_short && let Some(idx) = first_long {
        return AdmitDecision {
            pick: Some((idx, false)),
            deferred_follower,
            prioritized_short: false,
        };
    }
    AdmitDecision {
        pick: first_admissible,
        deferred_follower,
        prioritized_short: false,
    }
}

#[cfg(test)]
pub(super) fn select_next_admissible_index<V>(
    pending: &VecDeque<GenerateCommand>,
    active_prefill_prompts: &[&[u32]],
    prefix_cache: &PrefixCache<V>,
    consecutive_short_admits: usize,
) -> Option<(usize, bool)> {
    select_next_admissible_with_stats(
        pending,
        active_prefill_prompts,
        prefix_cache,
        consecutive_short_admits,
    )
    .pick
}

/// Summary report returned by [`benchmark_multi_agent_governance`] exercising the real production
/// `PrefixCache`, `wait_for_leader` fan-out dedup, short-prompt priority scheduling, and
/// Prometheus governance metrics without requiring a 35B checkpoint.
#[derive(Debug, Clone)]
pub struct MultiAgentGovernanceReport {
    /// Total fan-out duplicate prefill tokens eliminated by `wait_for_leader` across agents.
    pub fanout_tokens_saved: usize,
    /// Number of follower requests deferred behind an active prefilling leader.
    pub leader_dedups: usize,
    /// Number of short interactive prompts prioritized ahead of long prefills.
    pub short_prompts_prioritized: usize,
    /// Number of long prompts admitted after hitting the fairness cap (verifying zero starvation).
    pub long_prompts_admitted: usize,
    /// Whether `PIN_MAX_FRAC = 0.50` rejected an over-budget pin and protected pinned contexts.
    pub pin_budget_enforced: bool,
    /// Rendered Prometheus `/metrics` snippet from the run.
    pub prometheus_snapshot: String,
}

/// Runs a deterministic multi-agent governance benchmark against the production scheduler and
/// `PrefixCache` implementation (`clade:DES-477` V4-P6).
#[must_use]
pub fn benchmark_multi_agent_governance(
    num_agents: usize,
    shared_prefix_tokens: usize,
) -> MultiAgentGovernanceReport {
    let agents = num_agents.max(2);
    let prefix_len = shared_prefix_tokens.max(WAIT_FOR_LEADER_MIN_PREFIX);
    let metrics = ServerMetrics::new();
    let mut cache: PrefixCache<u32> = PrefixCache::with_recycle_pool(32, prefix_len * 4, 0);

    let shared: Vec<u32> = (0..u32::try_from(prefix_len).unwrap_or(2_048)).collect();
    let mut leader = shared.clone();
    leader.extend(500_000..500_064);

    let mut pending: VecDeque<GenerateCommand> = VecDeque::new();
    let make_req = |prompt_ids: Vec<u32>| {
        let (tx, _rx) = mpsc::unbounded_channel();
        GenerateCommand {
            prompt_ids,
            checkpoint_offsets: Vec::new(),
            image_spans: Vec::new(),
            images: Vec::new(),
            base_state_id: None,
            save_state: false,
            cache_drop: false,
            requested_state_id: None,
            params: SamplingParams::default(),
            matcher: None,
            matcher_activate_after: None,
            cancel: Arc::new(AtomicBool::new(false)),
            tx,
        }
    };

    for i in 1..agents {
        let mut follower = shared.clone();
        let tag = 600_000 + u32::try_from(i).unwrap_or(0) * 100;
        follower.extend(tag..(tag + 64));
        pending.push_back(make_req(follower));
    }
    for i in 0..2_u32 {
        let base = 800_000 + i * 4_000;
        pending.push_back(make_req((base..(base + 1_500)).collect()));
    }
    for i in 0..10_u32 {
        let base = 900_000 + i * 500;
        pending.push_back(make_req((base..(base + 128)).collect()));
    }

    let mut consecutive_short = 0_usize;
    let mut leader_dedups = 0_usize;
    let mut short_prioritized = 0_usize;
    let mut long_admitted = 0_usize;
    let active_leaders = [leader.as_slice()];

    while let Some(dec) = {
        let d =
            select_next_admissible_with_stats(&pending, &active_leaders, &cache, consecutive_short);
        if d.deferred_follower {
            leader_dedups += 1;
            metrics.record_wait_for_leader_dedup();
        }
        if d.prioritized_short {
            short_prioritized += 1;
            metrics.record_short_prompt_prioritized();
        }
        d.pick
    } {
        let (idx, is_short) = dec;
        let _ = pending.remove(idx);
        if is_short {
            consecutive_short = consecutive_short.saturating_add(1);
        } else {
            consecutive_short = 0;
            long_admitted += 1;
        }
    }

    let t0 = Instant::now();
    cache.insert(shared.clone(), 1, PrefixKind::SystemHeader, None);
    let mut fanout_tokens_saved = 0_usize;
    while let Some(req) = pending.pop_front() {
        fanout_tokens_saved += cache.longest_match_len(&req.prompt_ids);
    }

    let list0 = cache.list_contexts(t0);
    let sys_id = list0.contexts[0].id.clone();
    let pin_ok = cache
        .pin_context(&sys_id, Some(Duration::from_secs(30)), t0)
        .is_ok();
    metrics.set_contexts_pinned_tokens(cache.pinned_tokens());
    let big_ctx: Vec<u32> =
        (1_000_000..u32::try_from(1_000_000 + prefix_len * 2).unwrap_or(1_004_096)).collect();
    cache.insert(big_ctx, 2, PrefixKind::Conversation, None);
    let list1 = cache.list_contexts(t0);
    let big_id = list1
        .contexts
        .iter()
        .find(|c| c.id != sys_id)
        .map(|c| c.id.clone());
    let over_cap_rejected = big_id.is_some_and(|id| {
        matches!(
            cache.pin_context(&id, None, t0),
            Err(ContextOpError::PinBudgetExceeded(_))
        )
    });
    metrics.record_keepwarm_tick();

    MultiAgentGovernanceReport {
        fanout_tokens_saved,
        leader_dedups,
        short_prompts_prioritized: short_prioritized,
        long_prompts_admitted: long_admitted,
        pin_budget_enforced: pin_ok && over_cap_rejected,
        prometheus_snapshot: metrics.render_prometheus(),
    }
}
