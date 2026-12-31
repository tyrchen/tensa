use super::types::DRAFT_SHORTLIST_VOCAB;

/// Online Dinkelbach renewal-reward depth controller for solo Lightning MTP (`clade:RES-236` P0-1).
///
/// Learns the hardware-specific `draft(k) + verify(k+1)` latency curve `L(k) = c0 + c1 * k` via
/// damped EWLS blended with per-depth empirical EMAs (with calibrated outlier spike rejection),
/// tracks per-position conditional acceptance rates `p_j = P(accept_j | accept_{<j})`, and picks
/// `argmax_{k in 0..=max_k} [ (1 + sum_{i=1..k} prod_{t<i} p_t) - R * L(k) ]` every cycle.
#[derive(Debug, Clone)]
pub struct DinkelbachDepthModel {
    enabled: bool,
    warmup_steps: u8,
    pub(super) c0_ms: f32,
    pub(super) c1_ms: f32,
    s_w: f32,
    s_k: f32,
    s_k2: f32,
    s_y: f32,
    s_ky: f32,
    ema_ms_by_k: [f32; 5],
    seen_by_k: [f32; 5],
    pub(super) pos_acc: [f32; 4],
    ema_toks: f32,
    ema_ms: f32,
    total_obs: u32,
    steps_since_probe: u32,
}

impl DinkelbachDepthModel {
    const EWLS_DECAY: f32 = 0.92;
    const ACC_ALPHA: f32 = 0.18;
    const PROBE_INTERVAL_K0: u32 = 24;
    const PROBE_INTERVAL_UP: u32 = 16;

    /// Creates a new online depth model, honoring `TENSA_MTP_FIXED_DEPTH=1` opt-out.
    #[must_use]
    pub fn new(max_k: usize) -> Self {
        let fixed = std::env::var("TENSA_MTP_FIXED_DEPTH")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if fixed {
            Self::new_disabled(max_k)
        } else {
            Self::new_enabled(max_k)
        }
    }

    /// Creates an always-enabled model (useful for deterministic unit tests).
    #[must_use]
    pub fn new_enabled(max_k: usize) -> Self {
        let c0 = 11.0_f32;
        let c1 = 2.0_f32;
        let w = 1.5_f32;
        let k_mean = (max_k.min(3) as f32) * 0.5;
        let k_var = 1.5_f32;
        let s_k = w * k_mean;
        let s_k2 = w * (k_mean * k_mean + k_var);
        let s_y = w * (c0 + c1 * k_mean);
        let s_ky = c0 * s_k + c1 * s_k2;
        Self {
            enabled: true,
            warmup_steps: 0,
            c0_ms: c0,
            c1_ms: c1,
            s_w: w,
            s_k,
            s_k2,
            s_y,
            s_ky,
            ema_ms_by_k: [0.0; 5],
            seen_by_k: [0.0; 5],
            pos_acc: [0.75, 0.65, 0.55, 0.45],
            ema_toks: 2.2,
            ema_ms: c0 + c1 * 2.0,
            total_obs: 0,
            steps_since_probe: 0,
        }
    }

    /// Creates a pass-through disabled model that always returns `max_k`.
    #[must_use]
    pub fn new_disabled(max_k: usize) -> Self {
        let mut s = Self::new_enabled(max_k);
        s.enabled = false;
        s
    }

    /// Predicts cycle latency in milliseconds for speculative depth `k`.
    #[must_use]
    pub fn predict_cycle_ms(&self, k: usize) -> f32 {
        let lin = self.c0_ms + self.c1_ms * (k as f32);
        if k < self.ema_ms_by_k.len() && self.seen_by_k[k] > 0.0 {
            let alpha = self.seen_by_k[k] / (self.seen_by_k[k] + 1.5);
            alpha * self.ema_ms_by_k[k] + (1.0 - alpha) * lin
        } else {
            lin
        }
    }

    /// Current long-run throughput estimate in tokens/ms.
    #[must_use]
    pub fn rate_tok_per_ms(&self) -> f32 {
        (self.ema_toks / self.ema_ms.max(0.5)).clamp(0.01, 4.0)
    }

    /// Picks the Dinkelbach-optimal speculative depth `k in 0..=cap_k` for the upcoming cycle.
    pub fn choose_k(&mut self, cap_k: usize) -> usize {
        let cap = cap_k.min(4);
        if !self.enabled || cap == 0 {
            return cap;
        }
        if self.warmup_steps == 0 {
            self.warmup_steps = 1;
            return cap;
        }
        if self.warmup_steps == 1 && cap >= 2 {
            self.warmup_steps = 2;
            return cap - 1;
        }
        self.warmup_steps = 2;

        let rate = self.rate_tok_per_ms();
        let min_step = 0.25 * self.c1_ms;
        let mut best_k = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut cum = 1.0_f32;
        let mut expected = 1.0_f32;
        let mut cur_ms = 0.0_f32;

        for k in 0..=cap {
            let base = self.predict_cycle_ms(k);
            cur_ms = if k == 0 {
                base
            } else {
                base.max(cur_ms + min_step)
            };
            if k > 0 {
                cum *= self.pos_acc[k - 1].clamp(0.01, 0.99);
                expected += cum;
            }
            let val = expected - rate * cur_ms;
            if val > best_val {
                best_val = val;
                best_k = k;
            }
        }

        if best_k < cap {
            self.steps_since_probe = self.steps_since_probe.saturating_add(1);
            let interval = if best_k == 0 {
                Self::PROBE_INTERVAL_K0
            } else {
                Self::PROBE_INTERVAL_UP
            };
            if self.steps_since_probe >= interval {
                self.steps_since_probe = 0;
                return (best_k + 1).min(cap);
            }
        } else {
            self.steps_since_probe = 0;
        }
        best_k
    }

    /// Updates latency regression, per-depth EMA, and per-position conditional acceptance after a
    /// completed cycle of depth `k_used` with `accepted <= k_used` accepted drafts.
    pub fn observe(&mut self, k_used: usize, accepted: usize, cycle_ms: f32) {
        if !self.enabled || !cycle_ms.is_finite() || cycle_ms <= 0.1 || cycle_ms > 500.0 {
            return;
        }
        let k = k_used.min(4);
        let acc = accepted.min(k);
        let kf = k as f32;

        if self.total_obs == 0 {
            let est_c1 = (cycle_ms * 0.12).clamp(0.2, 12.0);
            let est_c0 = (cycle_ms - est_c1 * kf).clamp(0.5, 150.0);
            self.c0_ms = est_c0;
            self.c1_ms = est_c1;
            let w = 0.5_f32;
            self.s_w = w;
            self.s_k = w * kf;
            self.s_k2 = w * (kf * kf + 1.0);
            self.s_y = w * cycle_ms;
            self.s_ky = est_c0 * self.s_k + est_c1 * self.s_k2;
            self.ema_ms = cycle_ms;
            self.ema_toks = 1.0 + (acc as f32);
        }

        let lin = self.c0_ms + self.c1_ms * kf;
        let accept_timing = self.total_obs < 4 || cycle_ms <= (lin * 1.75).max(15.0);
        if accept_timing {
            self.total_obs = self.total_obs.saturating_add(1);
            let d = Self::EWLS_DECAY;
            self.s_w = self.s_w * d + 1.0;
            self.s_k = self.s_k * d + kf;
            self.s_k2 = self.s_k2 * d + kf * kf;
            self.s_y = self.s_y * d + cycle_ms;
            self.s_ky = self.s_ky * d + kf * cycle_ms;
            let det = self.s_w * self.s_k2 - self.s_k * self.s_k;
            if det > 0.20 {
                let c0 = (self.s_k2 * self.s_y - self.s_k * self.s_ky) / det;
                let c1 = (self.s_w * self.s_ky - self.s_k * self.s_y) / det;
                if c0.is_finite() && c1.is_finite() {
                    self.c0_ms = c0.clamp(0.5, 150.0);
                    self.c1_ms = c1.clamp(0.05, 40.0);
                }
            }
            let prev = self.seen_by_k[k];
            let w_new = prev * 0.85 + 1.0;
            self.ema_ms_by_k[k] = if prev == 0.0 {
                cycle_ms
            } else {
                (self.ema_ms_by_k[k] * prev * 0.85 + cycle_ms) / w_new
            };
            self.seen_by_k[k] = w_new.min(12.0);
            let toks = 1.0 + (acc as f32);
            self.ema_toks = 0.88 * self.ema_toks + 0.12 * toks;
            self.ema_ms = 0.88 * self.ema_ms + 0.12 * cycle_ms;
        }

        for p in self.pos_acc.iter_mut().take(acc.min(4)) {
            *p = (1.0 - Self::ACC_ALPHA) * *p + Self::ACC_ALPHA;
        }
        if acc < k && acc < 4 {
            self.pos_acc[acc] *= 1.0 - Self::ACC_ALPHA;
        }
    }
}

/// Lossless self-adapting BPE vocabulary row-prefix tier tracker for `draft_lm_head`
/// (`clade:RES-236` P1-6).
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveDraftVocab {
    enabled: bool,
    seen_max_regular: u32,
}

impl AdaptiveDraftVocab {
    const TIERS: [u32; 6] = [
        32_768,
        49_152,
        65_536,
        81_920,
        98_304,
        DRAFT_SHORTLIST_VOCAB,
    ];

    /// Creates a tracker honoring `TENSA_MTP_FULL_SHORTLIST=1` opt-out.
    #[must_use]
    pub fn new() -> Self {
        let full = std::env::var("TENSA_MTP_FULL_SHORTLIST")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self {
            enabled: !full,
            seen_max_regular: 0,
        }
    }

    /// Creates an always-enabled tracker (for tests).
    #[must_use]
    pub const fn new_enabled() -> Self {
        Self {
            enabled: true,
            seen_max_regular: 0,
        }
    }

    /// Observes a slice of prompt or verified tokens (ignoring special IDs `>= shortlist_vocab`).
    pub fn observe_tokens(&mut self, tokens: &[u32], shortlist_vocab: u32) {
        for &tok in tokens {
            if tok < shortlist_vocab && tok > self.seen_max_regular {
                self.seen_max_regular = tok;
            }
        }
    }

    /// Returns the active `draft_lm_head` row count (`<= shortlist_vocab`).
    #[must_use]
    pub fn active_vocab(&self, shortlist_vocab: u32) -> u32 {
        if !self.enabled {
            return shortlist_vocab;
        }
        for &tier in &Self::TIERS {
            if self.seen_max_regular < tier && tier <= shortlist_vocab {
                return tier;
            }
        }
        shortlist_vocab
    }
}

impl Default for AdaptiveDraftVocab {
    fn default() -> Self {
        Self::new()
    }
}

/// EWMA acceptance-rate & throughput-driven controller with hysteresis that dynamically selects
/// Batched MTP depth `K in {0, 1, 2}` (`clade:RFC-129` M2, `clade:RFC-131` M3, `clade:RFC-132`).
///
/// - Respects an explicit `TENSA_BATCHED_MTP_K` override (`0..=3`) when provided.
/// - Unlocks `K = 2` up to `B <= 32` (`S <= 96`), where MoE weight reads grow only `+9.7%` vs `S =
///   64` while delivering `+25–30%` more tokens per cycle.
/// - Enforces a minimum hold window (`>= 8` steps) and hysteresis bands (`0.55 / 0.65` for `B <=
///   8`, `0.45 / 0.58` for `B in 9..=32`, `0.25 / 0.33` for `K=1 <-> K=0`) plus same-bucket
///   sustained `tok/s` comparison so CUDA Graph caches never thrash and small-batch throughputs
///   never poison high-batch bursts.
/// - Periodically probes `K=1` every 32 steps while in `K=0` so high-entropy bursts automatically
///   recover speculative speedups once entropy drops.
#[derive(Debug, Clone)]
pub struct AdaptiveMtpController {
    override_k: Option<usize>,
    ewma_accept: f32,
    ewma_tps_k1: Option<f32>,
    ewma_tps_k2: Option<f32>,
    last_batch_bucket: usize,
    current_k: usize,
    steps_in_state: usize,
    steps_at_k0: usize,
    probing_from_k0: bool,
}

impl AdaptiveMtpController {
    const MIN_HOLD_STEPS: usize = 8;
    const K0_PROBE_INTERVAL: usize = 32;
    const EWMA_ALPHA: f32 = 0.15;
    /// Maximum batch size eligible for automatic `K = 2` (`S <= 96`).
    const MAX_AUTO_K2_BATCH: usize = 32;

    const fn batch_bucket(batch_size: usize) -> usize {
        match batch_size {
            0 => 0,
            1..=4 => 1,
            5..=8 => 2,
            9..=16 => 3,
            17..=32 => 4,
            _ => 5,
        }
    }

    /// Creates a controller with optional fixed `K` override (`0`, `1`, `2`, or `3`).
    #[must_use]
    pub const fn new(override_k: Option<usize>) -> Self {
        Self {
            override_k,
            ewma_accept: 0.70,
            ewma_tps_k1: None,
            ewma_tps_k2: None,
            last_batch_bucket: 0,
            current_k: 2,
            steps_in_state: 0,
            steps_at_k0: 0,
            probing_from_k0: false,
        }
    }

    /// Returns the current EWMA draft acceptance ratio in `[0.0, 1.0]`.
    #[must_use]
    pub const fn ewma_accept(&self) -> f32 {
        self.ewma_accept
    }

    /// Chooses speculative depth `K in {0, 1, 2}` for the upcoming step of batch size `batch_size`.
    pub fn choose_k(&mut self, batch_size: usize, can_k2: bool) -> usize {
        self.choose_k_max(batch_size, if can_k2 { 2 } else { 1 })
    }

    /// Chooses speculative depth `K in {0..=max_k}` (`max_k <= 3`, `clade:RFC-132` P3) for the
    /// upcoming step of batch size `batch_size`.
    pub fn choose_k_max(&mut self, batch_size: usize, max_k: usize) -> usize {
        let cap_k = max_k.min(3);
        if let Some(k) = self.override_k {
            return k.min(cap_k);
        }
        if self.current_k == 0 {
            self.steps_at_k0 = self.steps_at_k0.saturating_add(1);
            if self.steps_at_k0 >= Self::K0_PROBE_INTERVAL {
                self.steps_at_k0 = 0;
                self.probing_from_k0 = true;
                return 1.min(cap_k);
            }
            return 0;
        }
        if self.current_k >= 2 && batch_size > Self::MAX_AUTO_K2_BATCH {
            return 1.min(cap_k);
        }
        self.current_k.min(cap_k)
    }

    /// Updates the controller with `(accepted_drafts, total_drafted)` observed in the last step.
    pub fn observe(&mut self, accepted_drafts: usize, total_drafted: usize) {
        self.observe_inner(accepted_drafts, total_drafted, 0, self.current_k, None);
    }

    /// Updates the controller with `(accepted_drafts, total_drafted, batch_size, k_used, cycle_ms)`
    /// so high-batch workloads (`B in 9..=32`) adapt on both draft acceptance and real sustained
    /// `tok/s` within the same batch-size bucket (`clade:RFC-131` M3, `clade:RFC-132`).
    pub fn observe_with_cycle_ms(
        &mut self,
        accepted_drafts: usize,
        total_drafted: usize,
        batch_size: usize,
        k_used: usize,
        cycle_ms: f32,
    ) {
        let tps = if cycle_ms > 0.05 && batch_size > 0 {
            let emitted = batch_size.saturating_add(accepted_drafts) as f32;
            Some(emitted * 1000.0 / cycle_ms)
        } else {
            None
        };
        self.observe_inner(accepted_drafts, total_drafted, batch_size, k_used, tps);
    }

    fn observe_inner(
        &mut self,
        accepted_drafts: usize,
        total_drafted: usize,
        batch_size: usize,
        k_used: usize,
        cycle_tps: Option<f32>,
    ) {
        if self.override_k.is_some() || total_drafted == 0 {
            return;
        }
        let bucket = Self::batch_bucket(batch_size);
        if bucket != 0 && bucket != self.last_batch_bucket {
            self.last_batch_bucket = bucket;
            self.ewma_tps_k1 = None;
            self.ewma_tps_k2 = None;
        }
        if let Some(tps) = cycle_tps {
            let slot = match k_used {
                1 => Some(&mut self.ewma_tps_k1),
                2 => Some(&mut self.ewma_tps_k2),
                _ => None,
            };
            if let Some(target) = slot {
                *target = Some(match *target {
                    Some(prev) => (1.0 - Self::EWMA_ALPHA) * prev + Self::EWMA_ALPHA * tps,
                    None => tps,
                });
            }
        }
        let ratio = (accepted_drafts as f32 / total_drafted as f32).clamp(0.0, 1.0);
        if self.probing_from_k0 {
            self.probing_from_k0 = false;
            if ratio >= 0.33 {
                self.current_k = 1;
                self.ewma_accept = ratio.max(0.40);
                self.steps_in_state = 0;
                self.steps_at_k0 = 0;
            }
            return;
        }

        self.ewma_accept = (1.0 - Self::EWMA_ALPHA) * self.ewma_accept + Self::EWMA_ALPHA * ratio;
        self.steps_in_state = self.steps_in_state.saturating_add(1);
        if self.steps_in_state < Self::MIN_HOLD_STEPS {
            return;
        }

        let (k2_drop_floor, k2_rise_ceil) = if batch_size > 8 {
            (0.45_f32, 0.58_f32)
        } else {
            (0.55_f32, 0.65_f32)
        };
        let k2_slower_than_k1 = match (self.ewma_tps_k2, self.ewma_tps_k1) {
            (Some(t2), Some(t1)) => t2 < t1 * 0.95,
            _ => false,
        };

        match self.current_k {
            2 if self.ewma_accept < k2_drop_floor || k2_slower_than_k1 => {
                self.current_k = 1;
                self.steps_in_state = 0;
            }
            1 if self.ewma_accept < 0.25 => {
                self.current_k = 0;
                self.steps_in_state = 0;
                self.steps_at_k0 = 0;
            }
            1 if self.ewma_accept > k2_rise_ceil && !k2_slower_than_k1 => {
                self.current_k = 2;
                self.steps_in_state = 0;
            }
            _ => {}
        }
    }
}
