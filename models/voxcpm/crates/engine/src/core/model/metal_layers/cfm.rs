use std::{
    collections::HashMap,
    f32::consts::FRAC_PI_2,
    sync::{Arc, Mutex},
};

use half::bf16;

use super::{minicpm::MetalMiniCpmModel, primitives::MetalLinear};
use crate::{
    core::{
        config::{CfmConfig, LmConfig},
        error::{Result, VoxCpmError},
    },
    metal_runtime::{
        BufferSlice, CommandBatch, LoraWeights, MetalBuffer, MetalContext, MetalOps,
        MetalResidencySet, SafetensorsReader, ScratchArena,
    },
};

/// Sampling hyperparameters for a single [`MetalUnifiedCfm`] Euler ODE pass.
#[derive(Debug, Clone, Copy)]
pub struct CfmSampleOptions {
    /// Number of Euler ODE steps.
    pub n_timesteps: usize,
    /// Number of latent frames per patch.
    pub patch_size: usize,
    /// Initial Gaussian noise temperature.
    pub temperature: f32,
    /// Classifier-Free Guidance scale.
    pub cfg_value: f32,
    /// Whether to enable CFG-Zero* projection scaling and zero-init step.
    pub use_cfg_zero_star: bool,
}

/// Two-layer SiLU MLP for timestep and step-size conditioning.
#[derive(Debug)]
struct MetalTimestepEmbedding {
    linear_1: MetalLinear,
    linear_2: MetalLinear,
    embed_dim: usize,
}

impl MetalTimestepEmbedding {
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        in_channels: usize,
        embed_dim: usize,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let linear_1 = MetalLinear::load(
            reader,
            &format!("{prefix}.linear_1"),
            in_channels,
            embed_dim,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let linear_2 = MetalLinear::load(
            reader,
            &format!("{prefix}.linear_2"),
            embed_dim,
            embed_dim,
            true,
            None,
            None,
            ctx,
            residency,
        )?;
        Ok(Self {
            linear_1,
            linear_2,
            embed_dim,
        })
    }

    fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let h_bytes = rows * self.embed_dim * 2;
        let h_slice = arena.alloc_slice(h_bytes)?;
        self.linear_1.forward(ops, batch, arena, x, h_slice, rows)?;
        ops.silu_bf16(batch, h_slice, h_slice, rows * self.embed_dim)?;
        self.linear_2
            .forward(ops, batch, arena, h_slice, out, rows)?;
        arena.restore(mark);
        Ok(())
    }
}

/// Pure Metal VoxCPM2 Local Diffusion Transformer (`LocDiT V2`).
#[derive(Debug)]
pub struct MetalLocDiTV2 {
    in_proj: MetalLinear,
    cond_proj: MetalLinear,
    out_proj: MetalLinear,
    sin_freqs: Vec<f32>,
    time_mlp: MetalTimestepEmbedding,
    delta_time_mlp: MetalTimestepEmbedding,
    decoder: MetalMiniCpmModel,
    hidden_size: usize,
}

impl MetalLocDiTV2 {
    /// Loads `feat_decoder.estimator` weights at `prefix`.
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &LmConfig,
        in_channels: usize,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let hidden = config.hidden_size;
        let in_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.in_proj"),
            in_channels,
            hidden,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let cond_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.cond_proj"),
            in_channels,
            hidden,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let out_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.out_proj"),
            hidden,
            in_channels,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let half_dim = hidden / 2;
        let step = 10000.0_f32.ln() / ((half_dim - 1).max(1) as f32);
        let sin_freqs: Vec<f32> = (0..half_dim).map(|i| (-(i as f32) * step).exp()).collect();
        let time_mlp = MetalTimestepEmbedding::load(
            reader,
            &format!("{prefix}.time_mlp"),
            hidden,
            hidden,
            ctx,
            residency.as_deref_mut(),
        )?;
        let delta_time_mlp = MetalTimestepEmbedding::load(
            reader,
            &format!("{prefix}.delta_time_mlp"),
            hidden,
            hidden,
            ctx,
            residency.as_deref_mut(),
        )?;
        let decoder = MetalMiniCpmModel::load(
            reader,
            &format!("{prefix}.decoder"),
            config,
            None,
            ctx,
            residency,
        )?;

        Ok(Self {
            in_proj,
            cond_proj,
            out_proj,
            sin_freqs,
            time_mlp,
            delta_time_mlp,
            decoder,
            hidden_size: hidden,
        })
    }

    fn compute_sinusoidal_bf16(&self, val: f32) -> Vec<bf16> {
        let half = self.sin_freqs.len();
        let mut out = Vec::with_capacity(self.hidden_size);
        let scaled = val * 1000.0;
        for &f in &self.sin_freqs {
            out.push(bf16::from_f32((scaled * f).sin()));
        }
        for &f in &self.sin_freqs {
            out.push(bf16::from_f32((scaled * f).cos()));
        }
        debug_assert_eq!(out.len(), half * 2);
        out
    }

    /// Validates matching LoRA adapters keyed under `<prefix>.decoder.layers.*`.
    pub fn validate_lora(
        &self,
        prefix: &str,
        adapters: &HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        self.decoder
            .validate_lora(&format!("{prefix}.decoder"), adapters)
    }

    /// Attaches matching LoRA adapters keyed under `<prefix>.decoder.layers.*`.
    pub fn apply_lora(
        &mut self,
        prefix: &str,
        adapters: &mut HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        self.decoder
            .apply_lora(&format!("{prefix}.decoder"), adapters)
    }

    /// Removes all attached LoRA adapters.
    pub fn clear_lora(&mut self) {
        self.decoder.clear_lora();
    }
}

/// Cached timestep schedule + pre-evaluated `time_mlp + delta_time_mlp` output buffer for a
/// given `(n_timesteps, use_cfg_zero_star)`.
#[derive(Debug)]
struct CachedCfmSchedule {
    t_comb_buf: Arc<MetalBuffer>,
    step_dts: Vec<f32>,
    zero_init_steps: usize,
}

/// Pure Metal Conditional Flow Matching (`UnifiedCFM`) Euler ODE sampler.
///
/// Runs all `n_timesteps` steps in native `[patch_size, feat_dim]` layout inside a single
/// [`CommandBatch`] with FP32 ODE integration and BF16 transformer velocity estimation.
#[derive(Debug)]
pub struct MetalUnifiedCfm {
    in_channels: usize,
    cfm_params: CfmConfig,
    estimator: MetalLocDiTV2,
    mean_mode: bool,
    schedule_cache: Mutex<HashMap<(usize, bool), CachedCfmSchedule>>,
}

impl MetalUnifiedCfm {
    /// Wraps a loaded [`MetalLocDiTV2`] estimator.
    #[must_use]
    pub fn new(
        in_channels: usize,
        cfm_params: CfmConfig,
        estimator: MetalLocDiTV2,
        mean_mode: bool,
    ) -> Self {
        Self {
            in_channels,
            cfm_params,
            estimator,
            mean_mode,
            schedule_cache: Mutex::new(HashMap::new()),
        }
    }

    /// Default classifier-free guidance rate from model config.
    #[must_use]
    pub const fn default_cfg_rate(&self) -> f32 {
        self.cfm_params.inference_cfg_rate
    }

    /// Validates matching LoRA adapters for the underlying `LocDiT` estimator.
    pub fn validate_lora(
        &self,
        prefix: &str,
        adapters: &HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        self.estimator
            .validate_lora(&format!("{prefix}.estimator"), adapters)
    }

    /// Attaches matching LoRA adapters to the underlying `LocDiT` estimator.
    pub fn apply_lora(
        &mut self,
        prefix: &str,
        adapters: &mut HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        self.estimator
            .apply_lora(&format!("{prefix}.estimator"), adapters)
    }

    /// Removes all attached LoRA adapters.
    pub fn clear_lora(&mut self) {
        self.estimator.clear_lora();
    }

    /// Encodes all `opts.n_timesteps` Euler ODE steps inside `batch`, starting from `x_f32`
    /// (`[patch_size, in_channels]` F32, updated in-place to the denoised latent patch) and
    /// conditioning on:
    /// - `mu_bf16`: `[2, hidden_size]` BF16 (`[lm_to_dit, res_to_dit]`)
    /// - `cond_bf16`: `[prefix_len, in_channels]` BF16 (`prefix_feat_cond` in `(P, C)` layout)
    ///
    /// Precomputed timestep embedding buffers are pushed into `keepalive` until `batch` completes.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_euler_in_batch(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x_f32: BufferSlice<'_>,
        mu_bf16: BufferSlice<'_>,
        cond_bf16: BufferSlice<'_>,
        prefix_len: usize,
        opts: CfmSampleOptions,
        keepalive: &mut Vec<MetalBuffer>,
    ) -> Result<()> {
        if opts.n_timesteps == 0 {
            return Err(VoxCpmError::InvalidInput(
                "inference_timesteps must be >= 1".into(),
            ));
        }

        let single_branch = !opts.use_cfg_zero_star && (opts.cfg_value - 1.0).abs() < 1e-6;
        let cfg_batch = if single_branch { 1usize } else { 2usize };

        let hidden = self.estimator.hidden_size;
        let c_dim = self.in_channels;
        let p_len = opts.patch_size;
        let num_mu = 2usize;
        let seq_total = num_mu + 1 + prefix_len + p_len;
        let elems = p_len * c_dim;

        let mark = arena.mark();

        // Project `cond_bf16` once outside the Euler loop!
        let cond_proj_bytes = prefix_len * hidden * 2;
        let cond_proj_slice = arena.alloc_slice(cond_proj_bytes)?;
        self.estimator.cond_proj.forward(
            ops,
            batch,
            arena,
            cond_bf16,
            cond_proj_slice,
            prefix_len,
        )?;

        // Reuse pre-computed `t_comb = time_mlp(t_sin) + delta_time_mlp(dt_sin)` buffer across all
        // patches (zero sinusoidal recomputation and zero MLP dispatches per patch).
        let (t_comb_buf, step_dts, zero_init_steps) = {
            let mut cache_guard = self.schedule_cache.lock().map_err(|_| {
                VoxCpmError::InvalidInput("CFM schedule cache mutex poisoned".into())
            })?;
            let cache_key = (opts.n_timesteps, opts.use_cfg_zero_star);
            let entry = match cache_guard.entry(cache_key) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let sway_coef = 1.0_f32;
                    let t_span: Vec<f32> = (0..=opts.n_timesteps)
                        .map(|i| {
                            let lin = 1.0 - (i as f32) / (opts.n_timesteps as f32);
                            lin + sway_coef * ((FRAC_PI_2 * lin).cos() - 1.0 + lin)
                        })
                        .collect();
                    let zero_init_steps = if opts.use_cfg_zero_star {
                        ((t_span.len() as f32 * 0.04) as usize).max(1)
                    } else {
                        0
                    };
                    let mut step_t_embs: Vec<bf16> = Vec::with_capacity(opts.n_timesteps * hidden);
                    let mut step_dt_embs: Vec<bf16> = Vec::with_capacity(opts.n_timesteps * hidden);
                    let zero_sin = self.estimator.compute_sinusoidal_bf16(0.0);
                    let mut t_cur = t_span[0];
                    let mut dt_cur = t_span[0] - t_span[1];
                    let mut step_dts: Vec<f32> = Vec::with_capacity(opts.n_timesteps);
                    for step in 1..t_span.len() {
                        step_t_embs
                            .extend_from_slice(&self.estimator.compute_sinusoidal_bf16(t_cur));
                        if self.mean_mode {
                            step_dt_embs
                                .extend_from_slice(&self.estimator.compute_sinusoidal_bf16(dt_cur));
                        } else {
                            step_dt_embs.extend_from_slice(&zero_sin);
                        }
                        step_dts.push(dt_cur);
                        t_cur -= dt_cur;
                        if step < t_span.len() - 1 {
                            dt_cur = t_cur - t_span[step + 1];
                        }
                    }
                    let t_sin_buf = ops.ctx().buffer_from_slice(&step_t_embs)?;
                    let dt_sin_buf = ops.ctx().buffer_from_slice(&step_dt_embs)?;
                    let all_t_bytes = opts.n_timesteps * hidden * 2;
                    let t_comb_buf = ops.ctx().alloc_buffer(all_t_bytes)?;
                    let dt_tmp_buf = ops.ctx().alloc_buffer(all_t_bytes)?;
                    let init_arena = ScratchArena::new(ops.ctx(), (all_t_bytes * 4).max(65536))?;
                    let init_batch = ops.ctx().begin_batch()?;
                    self.estimator.time_mlp.forward(
                        ops,
                        &init_batch,
                        &init_arena,
                        t_sin_buf.as_slice(),
                        t_comb_buf.as_slice(),
                        opts.n_timesteps,
                    )?;
                    self.estimator.delta_time_mlp.forward(
                        ops,
                        &init_batch,
                        &init_arena,
                        dt_sin_buf.as_slice(),
                        dt_tmp_buf.as_slice(),
                        opts.n_timesteps,
                    )?;
                    ops.add_scaled_bf16(
                        &init_batch,
                        t_comb_buf.as_slice(),
                        dt_tmp_buf.as_slice(),
                        t_comb_buf.as_slice(),
                        1.0,
                        opts.n_timesteps * hidden,
                    )?;
                    init_batch.commit_and_wait()?;
                    e.insert(CachedCfmSchedule {
                        t_comb_buf: Arc::new(t_comb_buf),
                        step_dts,
                        zero_init_steps,
                    })
                }
            };
            (
                Arc::clone(&entry.t_comb_buf),
                entry.step_dts.clone(),
                entry.zero_init_steps,
            )
        };

        // Per-step working buffers inside the arena.
        let x_bf16_bytes = elems * 2;
        let x_proj_bytes = p_len * hidden * 2;
        let seq_bytes = cfg_batch * seq_total * hidden * 2;
        let tail_bytes = cfg_batch * p_len * hidden * 2;
        let vel_bf16_bytes = cfg_batch * elems * 2;
        let vel_f32_bytes = elems * 4;

        let x_bf16_slice = arena.alloc_slice(x_bf16_bytes)?;
        let x_proj_slice = arena.alloc_slice(x_proj_bytes)?;
        let seq_in_slice = arena.alloc_slice(seq_bytes)?;
        let seq_out_slice = arena.alloc_slice(seq_bytes)?;
        let tail_slice = arena.alloc_slice(tail_bytes)?;
        let vel_bf16_slice = arena.alloc_slice(vel_bf16_bytes)?;
        let vel_f32_slice = arena.alloc_slice(vel_f32_bytes)?;

        for (step_idx, &dt) in step_dts.iter().enumerate() {
            let step_num = step_idx + 1;
            if opts.use_cfg_zero_star && step_num <= zero_init_steps {
                continue;
            }

            ops.f32_to_bf16(batch, x_f32, x_bf16_slice, elems)?;
            self.estimator
                .in_proj
                .forward(ops, batch, arena, x_bf16_slice, x_proj_slice, p_len)?;

            let t_comb_step = t_comb_buf.subslice(step_idx * hidden * 2, hidden * 2)?;
            ops.assemble_dit_tokens_bf16(
                batch,
                mu_bf16,
                t_comb_step,
                cond_proj_slice,
                x_proj_slice,
                seq_in_slice,
                cfg_batch,
                num_mu,
                prefix_len,
                p_len,
                hidden,
            )?;

            self.estimator.decoder.forward_bidirectional(
                ops,
                batch,
                arena,
                seq_in_slice,
                seq_out_slice,
                cfg_batch,
                seq_total,
                keepalive,
            )?;

            let start_pos = num_mu + 1 + prefix_len;
            ops.slice_seq_tail_bf16(
                batch,
                seq_out_slice,
                tail_slice,
                cfg_batch,
                seq_total,
                start_pos,
                p_len,
                hidden,
            )?;

            self.estimator.out_proj.forward(
                ops,
                batch,
                arena,
                tail_slice,
                vel_bf16_slice,
                cfg_batch * p_len,
            )?;

            if single_branch {
                ops.bf16_to_f32(batch, vel_bf16_slice, vel_f32_slice, elems)?;
                ops.f32_euler_step(batch, x_f32, vel_f32_slice, dt, elems)?;
            } else {
                let pos_slice = vel_bf16_slice.subslice(0, elems * 2)?;
                let neg_slice = vel_bf16_slice.subslice(elems * 2, elems * 2)?;
                ops.cfm_cfg_euler_step(
                    batch,
                    x_f32,
                    pos_slice,
                    neg_slice,
                    1,
                    elems,
                    opts.cfg_value,
                    dt,
                    opts.use_cfg_zero_star,
                )?;
            }
        }

        arena.restore(mark);
        Ok(())
    }
}
