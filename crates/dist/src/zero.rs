//! ZeRO Stage 1 (Optimizer State Sharding) & ZeRO Stage 2 (Gradient + Optimizer State Sharding)
//! (`clade:DES-545` §5.3, `clade:PLAN-125` PR-8.1).
//!
//! Shards FP32 AdamW first/second moments (`m`, `v`) and FP32 master weights across `world_size`
//! ranks (`1 / world_size` optimizer-state memory per rank). Frozen parameters
//! (`requires_grad == false`) are excluded from sharding and never decayed. Unused trainable
//! parameters (`grad == None` on every rank) are skipped to stay bit-faithful to single-GPU AdamW.
#![forbid(unsafe_code)]

use std::{collections::HashMap, sync::Arc};

use tensa_core::DType;
use tensa_nn::Parameter;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    error::{DistError, Result},
    group::{ProcessGroup, ReduceOp, broadcast_params},
};

/// ZeRO memory-optimization stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroStage {
    /// Stage 1: shard AdamW optimizer states `(m, v)` across ranks (`AllReduce` grads +
    /// local shard step + `Broadcast` updated weights).
    Stage1,
    /// Stage 2: shard both reduced gradients and optimizer states across ranks (`ReduceScatter`
    /// padded gradient flat buffer + drop non-owned grads + local shard step + `AllGather` updated
    /// weights).
    Stage2,
}

/// Deterministic balanced trainable-parameter-to-rank assignment plan.
#[derive(Debug, Clone)]
pub struct ZeroShardPlan {
    /// Owner rank for each trainable parameter slot `0..num_trainable`.
    pub owner_rank: Vec<usize>,
    /// Trainable parameter slot indices owned by each rank.
    pub rank_params: Vec<Vec<usize>>,
    /// Total scalar elements assigned to each rank.
    pub rank_elems: Vec<usize>,
}

impl ZeroShardPlan {
    /// Assigns trainable parameters (`requires_grad == true`) greedily (largest-first) to balance
    /// optimizer-state memory across `world_size` ranks.
    ///
    /// # Errors
    /// Returns [`DistError::InvalidConfig`] if `world_size == 0`.
    pub fn build<B: PrimBackend>(params: &[Parameter<B>], world_size: usize) -> Result<Self> {
        if world_size == 0 {
            return Err(DistError::InvalidConfig(
                "world_size must be >= 1".to_owned(),
            ));
        }
        let trainable: Vec<usize> = params
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.requires_grad().then_some(i))
            .collect();
        let mut order: Vec<usize> = (0..trainable.len()).collect();
        order.sort_by(|&a, &b| {
            params[trainable[b]]
                .numel()
                .cmp(&params[trainable[a]].numel())
                .then_with(|| a.cmp(&b))
        });

        let mut owner_rank = vec![0_usize; trainable.len()];
        let mut rank_params = vec![Vec::new(); world_size];
        let mut rank_elems = vec![0_usize; world_size];

        for t_idx in order {
            let min_r = rank_elems
                .iter()
                .enumerate()
                .min_by_key(|&(r, &e)| (e, r))
                .map_or(0, |(r, _)| r);
            owner_rank[t_idx] = min_r;
            rank_params[min_r].push(t_idx);
            rank_elems[min_r] = rank_elems[min_r].saturating_add(params[trainable[t_idx]].numel());
        }
        for rp in &mut rank_params {
            rp.sort_unstable();
        }
        Ok(Self {
            owner_rank,
            rank_params,
            rank_elems,
        })
    }
}

/// Hyperparameters for [`ZeroAdamW`].
#[derive(Debug, Clone, Copy)]
pub struct ZeroAdamWConfig {
    /// Learning rate (`>= 0.0`, finite).
    pub lr: f32,
    /// Decoupled weight decay (`>= 0.0`, finite).
    pub weight_decay: f32,
    /// Exponential decay rate for first moment (`0.0 <= beta1 < 1.0`).
    pub beta1: f32,
    /// Exponential decay rate for second moment (`0.0 <= beta2 < 1.0`).
    pub beta2: f32,
    /// Numerical stability epsilon (`> 0.0`, finite).
    pub eps: f32,
    /// ZeRO sharding stage (`Stage1` or `Stage2`).
    pub stage: ZeroStage,
}

impl Default for ZeroAdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            weight_decay: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            stage: ZeroStage::Stage2,
        }
    }
}

impl ZeroAdamWConfig {
    fn validate(self) -> Result<()> {
        if !(self.lr.is_finite() && self.lr >= 0.0) {
            return Err(DistError::InvalidConfig(format!("invalid lr {}", self.lr)));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(DistError::InvalidConfig(format!(
                "invalid weight_decay {}",
                self.weight_decay
            )));
        }
        if !(self.beta1.is_finite() && (0.0..1.0).contains(&self.beta1)) {
            return Err(DistError::InvalidConfig(format!(
                "invalid beta1 {} (must be in [0, 1))",
                self.beta1
            )));
        }
        if !(self.beta2.is_finite() && (0.0..1.0).contains(&self.beta2)) {
            return Err(DistError::InvalidConfig(format!(
                "invalid beta2 {} (must be in [0, 1))",
                self.beta2
            )));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(DistError::InvalidConfig(format!(
                "invalid eps {} (must be > 0 and finite)",
                self.eps
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct AdamShardState {
    m: Vec<f32>,
    v: Vec<f32>,
    /// FP32 master weights for this shard so BF16/F16 parameters never lose sub-ULP updates.
    master: Vec<f32>,
}

/// ZeRO Stage 1 / Stage 2 sharded decoupled-weight-decay AdamW optimizer (`clade:PLAN-125` PR-8.1).
///
/// Only manages `requires_grad == true` parameters in its sharded `(m, v, master)` state, cutting
/// optimizer state memory by `world_size`x while maintaining exact numerical parity with unsharded
/// single-GPU AdamW and never decaying frozen parameters.
#[derive(Debug)]
pub struct ZeroAdamW<B: PrimBackend> {
    group: Arc<dyn ProcessGroup>,
    all_params: Vec<Parameter<B>>,
    trainable_params: Vec<Parameter<B>>,
    trainable_numels: Vec<usize>,
    cfg: ZeroAdamWConfig,
    plan: ZeroShardPlan,
    /// Stage 1 per-trainable-parameter local moment states (keyed by owned `t_idx`).
    stage1_states: HashMap<usize, AdamShardState>,
    /// Stage 2 flat shard moment state (`shard_len` elements owned by this rank).
    stage2_state: Option<AdamShardState>,
    total_elems: usize,
    shard_len: usize,
    step_count: u64,
}

impl<B: PrimBackend> ZeroAdamW<B> {
    /// Creates a new [`ZeroAdamW`] optimizer bound to `group` and `params`.
    ///
    /// # Errors
    /// Propagates invalid hyperparameter configuration or tensor readback errors.
    pub fn new(
        group: Arc<dyn ProcessGroup>,
        params: Vec<Parameter<B>>,
        cfg: ZeroAdamWConfig,
    ) -> Result<Self> {
        cfg.validate()?;
        let world = group.world_size();
        let rank = group.rank();
        let plan = ZeroShardPlan::build(&params, world)?;
        let trainable_params: Vec<Parameter<B>> = params
            .iter()
            .filter(|p| p.requires_grad())
            .cloned()
            .collect();
        let trainable_numels: Vec<usize> = trainable_params.iter().map(Parameter::numel).collect();
        let total_elems: usize = trainable_numels.iter().sum();
        let shard_len = total_elems.div_ceil(world);

        let mut stage1_states = HashMap::new();
        let stage2_state = match cfg.stage {
            ZeroStage::Stage1 => {
                for &t_idx in &plan.rank_params[rank] {
                    let n = trainable_numels[t_idx];
                    let master = trainable_params[t_idx].data().to_vec_f32()?;
                    stage1_states.insert(
                        t_idx,
                        AdamShardState {
                            m: vec![0.0_f32; n],
                            v: vec![0.0_f32; n],
                            master,
                        },
                    );
                }
                None
            }
            ZeroStage::Stage2 => {
                let padded_total = shard_len.checked_mul(world).ok_or_else(|| {
                    DistError::InvalidConfig("ZeRO-2 padded_total overflow".to_owned())
                })?;
                let mut flat_w = vec![0.0_f32; padded_total];
                let mut off = 0_usize;
                for p in &trainable_params {
                    let v = p.data().to_vec_f32()?;
                    flat_w[off..off + v.len()].copy_from_slice(&v);
                    off += v.len();
                }
                let start = rank * shard_len;
                Some(AdamShardState {
                    m: vec![0.0_f32; shard_len],
                    v: vec![0.0_f32; shard_len],
                    master: flat_w[start..start + shard_len].to_vec(),
                })
            }
        };

        Ok(Self {
            group,
            all_params: params,
            trainable_params,
            trainable_numels,
            cfg,
            plan,
            stage1_states,
            stage2_state,
            total_elems,
            shard_len,
            step_count: 0,
        })
    }

    /// Returns the trainable-parameter shard assignment plan (for Stage 1).
    #[must_use]
    pub const fn plan(&self) -> &ZeroShardPlan {
        &self.plan
    }

    /// Returns the total number of FP32 optimizer moment scalars (`m + v`) stored on *this* rank.
    #[must_use]
    pub fn local_state_scalars(&self) -> usize {
        match self.cfg.stage {
            ZeroStage::Stage1 => self
                .stage1_states
                .values()
                .map(|s| s.m.len() + s.v.len())
                .sum(),
            ZeroStage::Stage2 => self
                .stage2_state
                .as_ref()
                .map_or(0, |s| s.m.len() + s.v.len()),
        }
    }

    /// Completed optimization step count.
    #[must_use]
    pub const fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Clears gradients on all managed parameters.
    pub fn zero_grad(&self) {
        for p in &self.all_params {
            p.zero_grad();
        }
    }

    /// Broadcasts all parameter tensors (trainable + frozen) from `root` to every rank and
    /// refreshes local FP32 master-weight shards so every rank starts identically.
    ///
    /// # Errors
    /// Propagates invalid `root`, collective, or tensor errors.
    pub fn broadcast_parameters(&mut self, root: usize) -> Result<()> {
        broadcast_params(self.group.as_ref(), &self.all_params, root)?;
        let rank = self.group.rank();
        let world = self.group.world_size();
        match self.cfg.stage {
            ZeroStage::Stage1 => {
                for (&t_idx, st) in &mut self.stage1_states {
                    st.master = self.trainable_params[t_idx].data().to_vec_f32()?;
                }
            }
            ZeroStage::Stage2 => {
                if let Some(ref mut st) = self.stage2_state {
                    let padded_total = self.shard_len.checked_mul(world).ok_or_else(|| {
                        DistError::InvalidConfig("ZeRO-2 padded_total overflow".to_owned())
                    })?;
                    let mut flat_w = vec![0.0_f32; padded_total];
                    let mut off = 0_usize;
                    for p in &self.trainable_params {
                        let v = p.data().to_vec_f32()?;
                        flat_w[off..off + v.len()].copy_from_slice(&v);
                        off += v.len();
                    }
                    let start = rank * self.shard_len;
                    st.master
                        .copy_from_slice(&flat_w[start..start + self.shard_len]);
                }
            }
        }
        Ok(())
    }

    /// Executes one full ZeRO Stage 1 or Stage 2 synchronized AdamW step across all ranks.
    ///
    /// # Errors
    /// Propagates collective or tensor errors without advancing `step_count`.
    pub fn step(&mut self) -> Result<()> {
        if self.total_elems == 0 {
            self.step_count = self.step_count.saturating_add(1);
            return Ok(());
        }
        let next_step = self.step_count.saturating_add(1);
        match self.cfg.stage {
            ZeroStage::Stage1 => self.step_stage1(next_step)?,
            ZeroStage::Stage2 => self.step_stage2(next_step)?,
        }
        self.step_count = next_step;
        Ok(())
    }

    fn apply_adamw_slice(
        g: &[f32],
        active: Option<&[bool]>,
        state: &mut AdamShardState,
        cfg: ZeroAdamWConfig,
        step: u64,
    ) {
        let b1 = cfg.beta1;
        let b2 = cfg.beta2;
        let bc1 = 1.0 - b1.powi(step.min(i32::MAX as u64) as i32);
        let bc2 = 1.0 - b2.powi(step.min(i32::MAX as u64) as i32);
        let step_size = cfg.lr / bc1.max(1e-12);
        let wd_factor = 1.0 - cfg.lr * cfg.weight_decay;

        for i in 0..state.master.len() {
            if let Some(mask) = active
                && !mask[i]
            {
                continue;
            }
            let gi = g[i];
            let mi = b1 * state.m[i] + (1.0 - b1) * gi;
            let vi = b2 * state.v[i] + (1.0 - b2) * gi * gi;
            state.m[i] = mi;
            state.v[i] = vi;
            let denom = (vi / bc2.max(1e-12)).sqrt() + cfg.eps;
            state.master[i] = state.master[i] * wd_factor - step_size * (mi / denom);
        }
    }

    fn step_stage1(&mut self, next_step: u64) -> Result<()> {
        let rank = self.group.rank();
        let cfg = self.cfg;

        let mut participation: Vec<f32> = self
            .trainable_params
            .iter()
            .map(|p| if p.grad().is_some() { 1.0 } else { 0.0 })
            .collect();
        self.group
            .all_reduce_f32(&mut participation, ReduceOp::Sum)?;

        for (t_idx, (p, &expected_n)) in self
            .trainable_params
            .iter()
            .zip(&self.trainable_numels)
            .enumerate()
        {
            if participation[t_idx] == 0.0 {
                // Unused across all ranks: skip update & weight decay to match single-GPU AdamW.
                continue;
            }
            if p.numel() != expected_n {
                return Err(DistError::CollectiveMismatch(format!(
                    "ZeRO-1 param[{t_idx}] resized from {expected_n} to {} elements",
                    p.numel()
                )));
            }
            let mut g_host = match p.grad() {
                Some(g) => {
                    let v = g.to_vec_f32()?;
                    if v.len() != expected_n {
                        return Err(DistError::CollectiveMismatch(format!(
                            "ZeRO-1 param[{t_idx}] grad len {} != expected {expected_n}",
                            v.len()
                        )));
                    }
                    v
                }
                None => vec![0.0_f32; expected_n],
            };
            self.group.all_reduce_f32(&mut g_host, ReduceOp::Avg)?;

            let owner = self.plan.owner_rank[t_idx];
            let orig = p.data();
            let orig_dtype = orig.dtype();
            let mut w_host = if owner == rank {
                if let Some(st) = self.stage1_states.get_mut(&t_idx) {
                    Self::apply_adamw_slice(&g_host, None, st, cfg, next_step);
                    st.master.clone()
                } else {
                    orig.to_vec_f32()?
                }
            } else {
                vec![0.0_f32; expected_n]
            };
            self.group.broadcast_f32(&mut w_host, owner)?;
            let mut updated = Tensor::from_slice_f32(orig.device(), &w_host, orig.shape().clone())?;
            if orig_dtype != DType::F32 {
                updated = updated.to_dtype(orig_dtype)?;
            }
            p.set_data(updated);
        }
        Ok(())
    }

    fn step_stage2(&mut self, next_step: u64) -> Result<()> {
        let world = self.group.world_size();
        let rank = self.group.rank();
        let padded_total = self
            .shard_len
            .checked_mul(world)
            .ok_or_else(|| DistError::InvalidConfig("ZeRO-2 padded_total overflow".to_owned()))?;

        let mut participation: Vec<f32> = self
            .trainable_params
            .iter()
            .map(|p| if p.grad().is_some() { 1.0 } else { 0.0 })
            .collect();
        self.group
            .all_reduce_f32(&mut participation, ReduceOp::Sum)?;

        // 1. Pack local gradients & active element mask (validating bounds before wiping grads).
        let mut flat_grad = vec![0.0_f32; padded_total];
        let mut flat_active = vec![false; padded_total];
        let mut off = 0_usize;
        for (t_idx, (p, &expected_n)) in self
            .trainable_params
            .iter()
            .zip(&self.trainable_numels)
            .enumerate()
        {
            if p.numel() != expected_n {
                return Err(DistError::CollectiveMismatch(format!(
                    "ZeRO-2 param[{t_idx}] resized from {expected_n} to {} elements",
                    p.numel()
                )));
            }
            let is_active = participation[t_idx] > 0.0;
            if is_active {
                flat_active[off..off + expected_n].fill(true);
                if let Some(g) = p.grad() {
                    let g_v = g.to_vec_f32()?;
                    if g_v.len() != expected_n {
                        return Err(DistError::CollectiveMismatch(format!(
                            "ZeRO-2 param[{t_idx}] grad len {} != expected {expected_n}",
                            g_v.len()
                        )));
                    }
                    flat_grad[off..off + expected_n].copy_from_slice(&g_v);
                }
            }
            off += expected_n;
        }

        // 2. ReduceScatter(Avg): each rank receives ONLY its `shard_len` averaged gradient slice.
        let mut local_grad_shard = vec![0.0_f32; self.shard_len];
        self.group
            .reduce_scatter_f32(&flat_grad, &mut local_grad_shard, ReduceOp::Avg)?;
        drop(flat_grad);

        // Clear per-parameter grads only AFTER reduce_scatter succeeds (error-safe).
        for p in &self.trainable_params {
            p.zero_grad();
        }

        // 3. Apply sharded AdamW on FP32 master weights exclusively for this rank's active shard.
        let shard_start = rank * self.shard_len;
        let local_active = &flat_active[shard_start..shard_start + self.shard_len];
        let local_weight_shard = if let Some(ref mut st) = self.stage2_state {
            Self::apply_adamw_slice(
                &local_grad_shard,
                Some(local_active),
                st,
                self.cfg,
                next_step,
            );
            st.master.clone()
        } else {
            vec![0.0_f32; self.shard_len]
        };

        // 4. AllGather updated weight shards back across all ranks & scatter into trainable params.
        let mut flat_weight = vec![0.0_f32; padded_total];
        self.group
            .all_gather_f32(&local_weight_shard, &mut flat_weight)?;
        let mut read_off = 0_usize;
        for (t_idx, (p, &n)) in self
            .trainable_params
            .iter()
            .zip(&self.trainable_numels)
            .enumerate()
        {
            if participation[t_idx] > 0.0 {
                let orig = p.data();
                let orig_dtype = orig.dtype();
                let mut updated = Tensor::from_slice_f32(
                    orig.device(),
                    &flat_weight[read_off..read_off + n],
                    orig.shape().clone(),
                )?;
                if orig_dtype != DType::F32 {
                    updated = updated.to_dtype(orig_dtype)?;
                }
                p.set_data(updated);
            }
            read_off += n;
        }
        debug_assert_eq!(read_off, self.total_elems);
        Ok(())
    }
}
