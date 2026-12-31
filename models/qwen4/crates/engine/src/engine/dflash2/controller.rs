use super::{DFLASH2_MAX_BLOCK, DFlash2WeightFormat};

/// Online renewal-reward estimator (`Dinkelbach`) for DFlash2 draft verify depth (`0..=7`),
/// learning per-depth empirical target verification costs `v(j)` and acceptance calibration.
#[derive(Debug, Clone, Copy)]
pub struct DFlash2DepthModel {
    v0_ms: f32,
    v1_ms: f32,
    s_w: f32,
    s_j: f32,
    s_j2: f32,
    s_y: f32,
    s_jy: f32,
    ema_v: [f32; DFLASH2_MAX_BLOCK],
    seen_v: [f32; DFLASH2_MAX_BLOCK],
    ema_toks: f32,
    ema_ms: f32,
    pub(super) last_draft_ms: f32,
    total_obs: u32,
}

impl DFlash2DepthModel {
    /// Initializes a hardware-agnostic estimator bootstrapped from the first real verify latency.
    #[must_use]
    pub fn new(format: DFlash2WeightFormat) -> Self {
        let init_draft = match format {
            DFlash2WeightFormat::Mxfp4 | DFlash2WeightFormat::Q4Affine => 1.05,
            DFlash2WeightFormat::Q8Affine => 1.25,
            DFlash2WeightFormat::Bf16 => 1.75,
        };
        Self {
            v0_ms: 8.5,
            v1_ms: 1.8,
            s_w: 0.0,
            s_j: 0.0,
            s_j2: 0.0,
            s_y: 0.0,
            s_jy: 0.0,
            ema_v: [0.0; DFLASH2_MAX_BLOCK],
            seen_v: [0.0; DFLASH2_MAX_BLOCK],
            ema_toks: 3.5,
            ema_ms: init_draft + 15.0,
            last_draft_ms: init_draft,
            total_obs: 0,
        }
    }

    #[must_use]
    fn verify_cost_ms(&self, j: usize) -> f32 {
        let lin = self.v0_ms + self.v1_ms * (j as f32);
        if j < self.ema_v.len() && self.seen_v[j] > 0.0 {
            let alpha = self.seen_v[j] / (self.seen_v[j] + 1.5);
            alpha * self.ema_v[j] + (1.0 - alpha) * lin
        } else {
            lin
        }
    }

    /// Updates target verification cost & throughput rate after a verified cycle.
    pub fn observe_verify(&mut self, verified: usize, accepted: usize, verify_ms: f32) {
        if !verify_ms.is_finite() || verify_ms <= 0.1 || verify_ms > 200.0 {
            return;
        }
        let j = verified as f32;
        if self.total_obs == 0 {
            self.v0_ms = (verify_ms * 0.72).clamp(1.0, 120.0);
            self.v1_ms = ((verify_ms - self.v0_ms) / j.max(1.0)).clamp(0.1, 20.0);
            self.ema_ms = self.last_draft_ms + verify_ms;
        }
        let lin = self.v0_ms + self.v1_ms * j;
        if self.total_obs < 4 || verify_ms <= (lin * 1.75).max(15.0) {
            let decay = 0.92_f32;
            self.s_w = self.s_w * decay + 1.0;
            self.s_j = self.s_j * decay + j;
            self.s_j2 = self.s_j2 * decay + j * j;
            self.s_y = self.s_y * decay + verify_ms;
            self.s_jy = self.s_jy * decay + j * verify_ms;
            let det = self.s_w * self.s_j2 - self.s_j * self.s_j;
            if det > 0.25 {
                let v0 = (self.s_j2 * self.s_y - self.s_j * self.s_jy) / det;
                let v1 = (self.s_w * self.s_jy - self.s_j * self.s_y) / det;
                if v0.is_finite() && v1.is_finite() {
                    self.v0_ms = v0.clamp(0.5, 120.0);
                    self.v1_ms = v1.clamp(0.02, 20.0);
                }
            }
            if verified < self.ema_v.len() {
                let prev = self.seen_v[verified];
                let w_new = prev * 0.85 + 1.0;
                self.ema_v[verified] = if prev == 0.0 {
                    verify_ms
                } else {
                    (self.ema_v[verified] * prev * 0.85 + verify_ms) / w_new
                };
                self.seen_v[verified] = w_new.min(12.0);
            }
            let toks = 1.0 + (accepted as f32);
            let round_ms = self.last_draft_ms + verify_ms;
            self.ema_toks = 0.88 * self.ema_toks + 0.12 * toks;
            self.ema_ms = 0.88 * self.ema_ms + 0.12 * round_ms;
            self.total_obs = self.total_obs.saturating_add(1);
        }
    }

    /// Selects `j in min_drafts..=probs.len()` maximizing Dinkelbach renewal reward
    /// `E[tokens(j)] - R * (draft_ms + v(j))`.
    #[must_use]
    pub fn choose_depth(
        &self,
        probs: &[f32],
        min_drafts: usize,
        sharp: f32,
        draft_ms: f32,
    ) -> usize {
        let rate = (self.ema_toks / self.ema_ms.max(0.5)).clamp(0.02, 2.5);
        let min_step = 0.25 * self.v1_ms;
        let mut best_j = min_drafts.min(probs.len());
        let mut best_val = f32::NEG_INFINITY;
        let mut cum = 1.0_f32;
        let mut expected = 1.0_f32;
        let mut cur_v = 0.0_f32;
        for j in 0..=probs.len() {
            let base = self.verify_cost_ms(j);
            cur_v = if j == 0 {
                base
            } else {
                base.max(cur_v + min_step)
            };
            if j > 0 {
                cum *= probs[j - 1].clamp(1e-6, 1.0).powf(sharp);
                expected += cum;
            }
            if j >= min_drafts {
                let val = expected - rate * (draft_ms + cur_v);
                if val > best_val {
                    best_val = val;
                    best_j = j;
                }
            }
        }
        best_j
    }

    /// Selects tree node count `n in min_drafts..=path_logprobs.len()` maximizing Dinkelbach
    /// renewal reward `E_tree[tokens(n)] - R * (draft_ms + v(n))` where each tree node `r`
    /// contributes exact acceptance probability `exp(path_logprobs[r] * sharp)` (linearity of
    /// expectation over mutually exclusive branches!).
    #[must_use]
    pub fn choose_tree_nodes(
        &self,
        path_logprobs: &[f32],
        min_drafts: usize,
        sharp: f32,
        draft_ms: f32,
    ) -> usize {
        let rate = (self.ema_toks / self.ema_ms.max(0.5)).clamp(0.02, 2.5);
        let min_step = 0.25 * self.v1_ms;
        let mut best_n = min_drafts.min(path_logprobs.len());
        let mut best_val = f32::NEG_INFINITY;
        let mut expected = 1.0_f32;
        let mut cur_v = 0.0_f32;
        for n in 0..=path_logprobs.len() {
            let base = self.verify_cost_ms(n);
            cur_v = if n == 0 {
                base
            } else {
                base.max(cur_v + min_step)
            };
            if n > 0 {
                expected += (path_logprobs[n - 1] * sharp).exp().clamp(0.0, 1.0);
            }
            if n >= min_drafts {
                let val = expected - rate * (draft_ms + cur_v);
                if val > best_val {
                    best_val = val;
                    best_n = n;
                }
            }
        }
        best_n
    }
}

/// Online adaptive controller for Batched Continuous-Batching DFlash2 (`B = 2..=8`,
/// `clade:DES-478` V5-P4).
///
/// Tracks per-batch-bucket EWMA draft acceptance and steady-state `tok/s`:
/// - Suspends Batched DFlash2 (falling back to Batched MTP / non-speculative) when acceptance stays
///   below the break-even floor (`< 0.25` for `MIN_HOLD_STEPS` consecutive steps at `B in 2..=4`,
///   or `< 0.32` at `B in 5..=8`), preventing wasted `3*B` verify bandwidth on high-entropy
///   workloads.
/// - Periodically probes DFlash2 every `PROBE_INTERVAL` steps while suspended so low-entropy phases
///   recover full speculative speedups automatically.
/// - Respects optional `TENSA_BATCHED_DFLASH2_K` override (`0` disables, `2` forces enabled).
#[derive(Debug, Clone)]
pub struct AdaptiveDFlash2Controller {
    override_k: Option<usize>,
    ewma_accept: [f32; 3],
    ewma_tps: [Option<f32>; 3],
    active: [bool; 3],
    low_streak: [usize; 3],
    suspended_steps: [usize; 3],
    probing: [bool; 3],
}

impl AdaptiveDFlash2Controller {
    const EWMA_ALPHA: f32 = 0.18;
    const MIN_HOLD_STEPS: usize = 6;
    const PROBE_INTERVAL: usize = 32;

    const fn bucket(batch_size: usize) -> usize {
        match batch_size {
            0..=1 => 0,
            2..=4 => 1,
            _ => 2,
        }
    }

    const fn breakeven_accept(bucket: usize) -> f32 {
        match bucket {
            0 => 0.18,
            1 => 0.25,
            _ => 0.32,
        }
    }

    /// Creates a new controller with optional fixed depth override (`None` = adaptive).
    #[must_use]
    pub const fn new(override_k: Option<usize>) -> Self {
        Self {
            override_k,
            ewma_accept: [0.60; 3],
            ewma_tps: [None; 3],
            active: [true; 3],
            low_streak: [0; 3],
            suspended_steps: [0; 3],
            probing: [false; 3],
        }
    }

    /// Builds a controller honoring `TENSA_BATCHED_DFLASH2_K` (`0` disables, `2` forces on).
    #[must_use]
    pub fn from_env() -> Self {
        let override_k = std::env::var("TENSA_BATCHED_DFLASH2_K")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        Self::new(override_k)
    }

    /// Returns the recommended batched DFlash2 depth (`0` = fall back to MTP/non-spec, `2` = use
    /// Batched DFlash2 K=2) for `batch_size`.
    pub fn choose_k(&mut self, batch_size: usize, max_k: usize) -> usize {
        let cap = max_k.min(2);
        if cap == 0 || !(2..=8).contains(&batch_size) {
            return 0;
        }
        if let Some(k) = self.override_k {
            return k.min(cap);
        }
        let b = Self::bucket(batch_size);
        if self.active[b] {
            return cap;
        }
        self.suspended_steps[b] = self.suspended_steps[b].saturating_add(1);
        if self.suspended_steps[b] >= Self::PROBE_INTERVAL {
            self.suspended_steps[b] = 0;
            self.probing[b] = true;
            return cap;
        }
        0
    }

    /// Records one completed steady-state Batched DFlash2 step.
    pub fn observe(
        &mut self,
        accepted_drafts: usize,
        total_drafted: usize,
        batch_size: usize,
        cycle_ms: f32,
    ) {
        if self.override_k.is_some() || total_drafted == 0 || batch_size < 2 {
            return;
        }
        let b = Self::bucket(batch_size);
        let rate = (accepted_drafts as f32 / total_drafted as f32).clamp(0.0, 1.0);
        let thresh = Self::breakeven_accept(b);

        if cycle_ms > 0.05 {
            let tps = (batch_size.saturating_add(accepted_drafts) as f32) * 1000.0 / cycle_ms;
            self.ewma_tps[b] = Some(match self.ewma_tps[b] {
                Some(prev) => (1.0 - Self::EWMA_ALPHA) * prev + Self::EWMA_ALPHA * tps,
                None => tps,
            });
        }

        if self.probing[b] {
            self.probing[b] = false;
            self.ewma_accept[b] = rate;
            if rate >= thresh + 0.05 {
                self.active[b] = true;
                self.low_streak[b] = 0;
            }
            return;
        }

        self.ewma_accept[b] =
            (1.0 - Self::EWMA_ALPHA) * self.ewma_accept[b] + Self::EWMA_ALPHA * rate;
        if self.ewma_accept[b] < thresh {
            self.low_streak[b] = self.low_streak[b].saturating_add(1);
            if self.low_streak[b] >= Self::MIN_HOLD_STEPS {
                self.active[b] = false;
                self.low_streak[b] = 0;
                self.suspended_steps[b] = 0;
            }
        } else {
            self.low_streak[b] = 0;
        }
    }

    /// Current EWMA draft acceptance ratio for `batch_size`'s bucket.
    #[must_use]
    pub const fn ewma_accept(&self, batch_size: usize) -> f32 {
        self.ewma_accept[Self::bucket(batch_size)]
    }

    /// Current EWMA sustained throughput (`tok/s`) for `batch_size`'s bucket, if observed.
    #[must_use]
    pub const fn ewma_tps(&self, batch_size: usize) -> Option<f32> {
        self.ewma_tps[Self::bucket(batch_size)]
    }
}
