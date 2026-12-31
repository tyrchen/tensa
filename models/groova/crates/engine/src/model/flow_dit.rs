//! 16-layer MiniCPM4 `FlowHead` DiT estimator with `cond_free_layers=5` and zero-host-sync
//! on-device Conditional Flow Matching solver (Sway Sampling, `history_noise`, CFG-Zero*, and APG)
//! (`clade:RFC-174`, `clade:DES-597` §3).

use std::f32::consts::FRAC_PI_2;

use crate::{
    core::{config::DiTConfig, error::Result, types::OdeSolver},
    gpu::{
        BufferSlice, GroovaGpu, PackedLinear, ScopedBatch, SharedBuffer, WeightLoader,
        ops::CfmStepMode,
    },
    model::qwen_lm::RopeTables,
};

#[derive(Debug)]
struct DiTLayer {
    input_norm: SharedBuffer,
    post_attn_norm: SharedBuffer,
    qkv_proj: PackedLinear,
    o_proj: PackedLinear,
    gate_up_proj: PackedLinear,
    down_proj: PackedLinear,
}

impl DiTLayer {
    fn load(
        loader: &WeightLoader,
        gpu: &GroovaGpu,
        prefix: &str,
        cfg: &DiTConfig,
        bits: Option<u8>,
    ) -> Result<Self> {
        let h = cfg.hidden_dim;
        let hd = cfg.resolved_head_dim();
        let q_dim = cfg.num_heads * hd;

        let (input_norm, _) =
            loader.load_bf16_buffer(gpu, &format!("{prefix}.input_layernorm.weight"))?;
        let (post_attn_norm, _) =
            loader.load_bf16_buffer(gpu, &format!("{prefix}.post_attention_layernorm.weight"))?;
        let qkv_proj = loader.load_fused_qkv(
            gpu,
            &format!("{prefix}.self_attn"),
            h,
            q_dim,
            q_dim,
            false,
            bits,
        )?;
        let o_proj = loader.load_linear(
            gpu,
            &format!("{prefix}.self_attn.o_proj"),
            q_dim,
            h,
            false,
            bits,
        )?;
        let gate_up_proj =
            loader.load_fused_gate_up(gpu, &format!("{prefix}.mlp"), h, cfg.ffn_dim, bits)?;
        let down_proj = loader.load_linear(
            gpu,
            &format!("{prefix}.mlp.down_proj"),
            cfg.ffn_dim,
            h,
            false,
            bits,
        )?;

        Ok(Self {
            input_norm,
            post_attn_norm,
            qkv_proj,
            o_proj,
            gate_up_proj,
            down_proj,
        })
    }

    fn byte_len(&self) -> usize {
        self.input_norm.byte_len()
            + self.post_attn_norm.byte_len()
            + self.qkv_proj.byte_len()
            + self.o_proj.byte_len()
            + self.gate_up_proj.byte_len()
            + self.down_proj.byte_len()
    }
}

#[derive(Debug)]
struct TimestepMlp {
    linear_1: PackedLinear,
    linear_2: PackedLinear,
}

impl TimestepMlp {
    fn load(loader: &WeightLoader, gpu: &GroovaGpu, prefix: &str, dim: usize) -> Result<Self> {
        // Keep timestep MLPs in lossless BF16 (evaluated once per song for the t_emb_table).
        Ok(Self {
            linear_1: loader.load_linear(
                gpu,
                &format!("{prefix}.linear_1"),
                dim,
                dim,
                true,
                None,
            )?,
            linear_2: loader.load_linear(
                gpu,
                &format!("{prefix}.linear_2"),
                dim,
                dim,
                true,
                None,
            )?,
        })
    }

    fn byte_len(&self) -> usize {
        self.linear_1.byte_len() + self.linear_2.byte_len()
    }
}

/// Pre-allocated static scratch arena for zero-allocation, zero-sync 39-step CFM ODE execution.
#[derive(Debug)]
pub struct FlowDiTScratch {
    /// Current latent `x_t` in FP32 `[patch_size, feat_dim]`.
    pub x_f32: SharedBuffer,
    /// Current latent `x_t` in BF16 `[patch_size, feat_dim]` for `in_proj`.
    pub x_bf16: SharedBuffer,
    /// Sliding history conditioning frames `[cond_len, feat_dim]` FP32.
    pub cond_f32: SharedBuffer,
    /// Per-patch Gaussian noise for history conditioning `[cond_len, feat_dim]` FP32.
    pub hist_noise_f32: SharedBuffer,
    /// Valid frame mask `[cond_len]` `u8` (`0` or `1`).
    pub cond_mask_u8: SharedBuffer,
    /// Noised history input `[cond_len, feat_dim]` BF16.
    pub cond_noisy_bf16: SharedBuffer,
    /// Persistent APG momentum running average `[patch_size, feat_dim]` FP32.
    pub apg_mom_f32: SharedBuffer,
    /// Previous step guided velocity `[patch_size * feat_dim]` FP32 for 2nd-order AB2 ODE.
    pub prev_v_f32: SharedBuffer,
    /// Projected `x` `[patch_size, hidden]` BF16.
    pub x_proj: SharedBuffer,
    /// Projected `cond` `[cond_len, hidden]` BF16.
    pub cond_proj: SharedBuffer,
    /// Precomputed timestep embedding table `[max_steps, hidden]` BF16.
    pub t_emb_table: SharedBuffer,
    /// Packed CFG input & residual stream `[2 * seq_len, hidden]` BF16.
    pub hidden: SharedBuffer,
    /// Post-RMSNorm `[2 * seq_len, hidden]` BF16.
    pub norm_out: SharedBuffer,
    /// Fused QKV `[2 * seq_len, 3 * q_dim]` BF16.
    pub qkv: SharedBuffer,
    /// Split Q/K/V `[2 * seq_len, q_dim]` BF16.
    pub q: SharedBuffer,
    /// Split K `[2 * seq_len, q_dim]` BF16.
    pub k: SharedBuffer,
    /// Split V `[2 * seq_len, q_dim]` BF16.
    pub v: SharedBuffer,
    /// Attention output `[2 * seq_len, q_dim]` BF16.
    pub attn_out: SharedBuffer,
    /// Residual delta `[2 * seq_len, hidden]` BF16.
    pub delta: SharedBuffer,
    /// Saved post-early-layer hidden state `[2 * seq_len, hidden]` BF16 for DiT residual caching.
    pub mid_save: SharedBuffer,
    /// Cached deep-layer residual delta `[2 * seq_len, hidden]` BF16 for alternating-step reuse.
    pub cached_deep_delta: SharedBuffer,
    /// Fused GateUp `[2 * seq_len, 2 * ffn_dim]` BF16.
    pub gate_up: SharedBuffer,
    /// SwiGLU `[2 * seq_len, ffn_dim]` BF16.
    pub swiglu: SharedBuffer,
    /// Sliced tail `[2 * patch_size, hidden]` BF16.
    pub tail_hidden: SharedBuffer,
    /// Predicted conditional + unconditional velocities `[2 * patch_size, feat_dim]` BF16.
    pub pred_both: SharedBuffer,
    /// Maximum ODE steps supported in `t_emb_table`.
    pub max_steps: usize,
}

impl FlowDiTScratch {
    /// Allocates all fixed-address scratch buffers for `cfg`, `feat_dim`, `patch_size`, and
    /// `max_steps` (typically `200`).
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on allocation failure.
    pub fn new(
        gpu: &GroovaGpu,
        cfg: &DiTConfig,
        feat_dim: usize,
        patch_size: usize,
        max_steps: usize,
    ) -> Result<Self> {
        let cond_len = cfg.cond_history_patches * patch_size;
        let mu_tokens = 2usize; // lm_to_dit_proj + res_to_dit_proj
        let seq_len = mu_tokens + 1 + cond_len + patch_size;
        let rows = 2 * seq_len;
        let h = cfg.hidden_dim;
        let q_dim = cfg.num_heads * cfg.resolved_head_dim();
        let ffn = cfg.ffn_dim;
        let patch_elems = patch_size * feat_dim;
        let cond_elems = cond_len * feat_dim;

        Ok(Self {
            x_f32: gpu.alloc_buffer(patch_elems * 4)?,
            x_bf16: gpu.alloc_buffer(patch_elems * 2)?,
            cond_f32: gpu.alloc_zeroed(cond_elems * 4)?,
            hist_noise_f32: gpu.alloc_zeroed(cond_elems * 4)?,
            cond_mask_u8: gpu.alloc_zeroed(cond_len.max(16))?,
            cond_noisy_bf16: gpu.alloc_buffer(cond_elems * 2)?,
            apg_mom_f32: gpu.alloc_zeroed(patch_elems * 4)?,
            prev_v_f32: gpu.alloc_zeroed(patch_elems * 4)?,
            x_proj: gpu.alloc_buffer(patch_size * h * 2)?,
            cond_proj: gpu.alloc_buffer(cond_len * h * 2)?,
            t_emb_table: gpu.alloc_buffer(max_steps.max(1) * h * 2)?,
            hidden: gpu.alloc_buffer(rows * h * 2)?,
            norm_out: gpu.alloc_buffer(rows * h * 2)?,
            qkv: gpu.alloc_buffer(rows * 3 * q_dim * 2)?,
            q: gpu.alloc_buffer(rows * q_dim * 2)?,
            k: gpu.alloc_buffer(rows * q_dim * 2)?,
            v: gpu.alloc_buffer(rows * q_dim * 2)?,
            attn_out: gpu.alloc_buffer(rows * q_dim * 2)?,
            delta: gpu.alloc_buffer(rows * h * 2)?,
            mid_save: gpu.alloc_buffer(rows * h * 2)?,
            cached_deep_delta: gpu.alloc_buffer(rows * h * 2)?,
            gate_up: gpu.alloc_buffer(rows * 2 * ffn * 2)?,
            swiglu: gpu.alloc_buffer(rows * ffn * 2)?,
            tail_hidden: gpu.alloc_buffer(2 * patch_size * h * 2)?,
            pred_both: gpu.alloc_buffer(2 * patch_elems * 2)?,
            max_steps,
        })
    }

    /// Resets sliding history buffers to all zeros at the start of a new song.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on write failure.
    pub fn reset_history(
        &mut self,
        gpu: &GroovaGpu,
        cond_len: usize,
        feat_dim: usize,
    ) -> Result<()> {
        let zeros_f32 = vec![0.0_f32; cond_len * feat_dim];
        let zeros_u8 = vec![0u8; cond_len];
        gpu.write_slice(&mut self.cond_f32, &zeros_f32)?;
        gpu.write_slice(&mut self.cond_mask_u8, &zeros_u8)?;
        Ok(())
    }
}

/// Hyperparameters for a [`FlowHeadDiT::solve_euler_zero_sync`] call.
#[derive(Debug, Clone, Copy)]
pub struct CfmSolveOptions {
    /// Number of Euler ODE steps (`40` default).
    pub n_timesteps: usize,
    /// Classifier-Free Guidance scale (`1.5` default).
    pub cfg_value: f32,
    /// Enable CFG-Zero* scaling and zero-init step (`true` default).
    pub use_cfg_zero_star: bool,
    /// Fraction of steps using CFG-Zero* before switching to APG (`0.5` default).
    pub apg_switch_ratio: f32,
    /// APG parallel guidance weight (`0.0` default).
    pub apg_eta: f32,
    /// APG momentum decay (`-0.5` default).
    pub apg_momentum: f32,
    /// APG L2 norm clip threshold (`0.0` disables clipping).
    pub apg_norm_threshold: f32,
    /// ODE numerical integrator (`Euler` official default, `Ab2` 2nd-order multistep).
    pub ode_solver: OdeSolver,
    /// Fraction of ODE steps running full `B=2` CFG before switching to `B=1` cond-only (`1.0`
    /// default).
    pub cfg_end_ratio: f32,
    /// Deep-layer residual cache stride (`1` disabled default, `2` alternating step reuse).
    pub dit_cache_stride: usize,
}

/// 16-layer MiniCPM4 `FlowHead` DiT estimator + precomputed history-noise statistics.
#[derive(Debug)]
pub struct FlowHeadDiT {
    /// DiT configuration.
    pub cfg: DiTConfig,
    /// Acoustic latent channels (`64`).
    pub feat_dim: usize,
    /// Acoustic patch frames (`4`).
    pub patch_size: usize,
    in_proj: PackedLinear,
    cond_proj: PackedLinear,
    out_proj: PackedLinear,
    time_mlp: TimestepMlp,
    delta_time_mlp: TimestepMlp,
    layers: Vec<DiTLayer>,
    final_norm: SharedBuffer,
    rope: RopeTables,
    hist_mean: SharedBuffer,
    hist_std: SharedBuffer,
}

impl FlowHeadDiT {
    /// Loads `feat_decoder.estimator.*` from `loader` (`bits` controls DiT linear quantization).
    ///
    /// # Errors
    /// Returns [`GroovaError`] on missing key, shape mismatch, or upload failure.
    pub fn load(
        loader: &WeightLoader,
        gpu: &GroovaGpu,
        cfg: DiTConfig,
        feat_dim: usize,
        patch_size: usize,
        bits: Option<u8>,
    ) -> Result<Self> {
        let pfx = "feat_decoder.estimator";
        let h = cfg.hidden_dim;

        let in_proj =
            loader.load_linear(gpu, &format!("{pfx}.in_proj"), feat_dim, h, true, bits)?;
        let cond_proj =
            loader.load_linear(gpu, &format!("{pfx}.cond_proj"), feat_dim, h, true, bits)?;
        let out_proj =
            loader.load_linear(gpu, &format!("{pfx}.out_proj"), h, feat_dim, true, bits)?;
        let time_mlp = TimestepMlp::load(loader, gpu, &format!("{pfx}.time_mlp"), h)?;
        let delta_time_mlp = TimestepMlp::load(loader, gpu, &format!("{pfx}.delta_time_mlp"), h)?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(DiTLayer::load(
                loader,
                gpu,
                &format!("{pfx}.decoder.layers.{i}"),
                &cfg,
                bits,
            )?);
        }
        let (final_norm, _) =
            loader.load_bf16_buffer(gpu, &format!("{pfx}.decoder.norm.weight"))?;

        let seq_len = 2 + 1 + cfg.cond_history_patches * patch_size + patch_size;
        let rope = RopeTables::build(gpu, seq_len.max(64), cfg.resolved_head_dim(), 10_000.0)?;
        let (mean_vec, std_vec) = cfg.cfm_config.resolved_stats(feat_dim)?;
        let hist_mean = gpu.buffer_from_slice(&mean_vec)?;
        let hist_std = gpu.buffer_from_slice(&std_vec)?;

        Ok(Self {
            cfg,
            feat_dim,
            patch_size,
            in_proj,
            cond_proj,
            out_proj,
            time_mlp,
            delta_time_mlp,
            layers,
            final_norm,
            rope,
            hist_mean,
            hist_std,
        })
    }

    /// Total GPU weight bytes owned by `FlowHeadDiT`.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.in_proj.byte_len()
            + self.cond_proj.byte_len()
            + self.out_proj.byte_len()
            + self.time_mlp.byte_len()
            + self.delta_time_mlp.byte_len()
            + self.layers.iter().map(DiTLayer::byte_len).sum::<usize>()
            + self.final_norm.byte_len()
    }

    /// Computes Sway Sampling schedule `t_span[0..=n_timesteps]` matching `flow_matching.py`.
    #[must_use]
    pub fn sway_t_span(n_timesteps: usize, sway_coef: f32) -> Vec<f32> {
        let mut span = Vec::with_capacity(n_timesteps + 1);
        for i in 0..=n_timesteps {
            let u = 1.0_f32 - (i as f32) / (n_timesteps as f32);
            let t = u + sway_coef * ((FRAC_PI_2 * u).cos() - 1.0 + u);
            span.push(t);
        }
        span
    }

    /// Precomputes `t_emb_table[0..n_timesteps, hidden]` once per generation request so the
    /// 39-step ODE hot loop performs ZERO timestep MLP launches (`clade:DES-597` §3).
    ///
    /// # Errors
    /// Returns [`GroovaError`] on GPU execution failure.
    pub fn precompute_timestep_table(
        &self,
        gpu: &GroovaGpu,
        scratch: &FlowDiTScratch,
        t_span: &[f32],
    ) -> Result<()> {
        let n_steps = t_span.len().saturating_sub(1);
        if n_steps == 0 || n_steps > scratch.max_steps {
            return Err(crate::core::error::GroovaError::Shape(format!(
                "precompute_timestep_table n_steps ({n_steps}) outside 1..={}",
                scratch.max_steps
            )));
        }
        let h = self.cfg.hidden_dim;
        let mut sin_t_host = Vec::with_capacity(n_steps * h);
        let mut sin_dt_host = Vec::with_capacity(n_steps * h);
        for s in 0..n_steps {
            let t = t_span[s];
            let dt = if self.cfg.dit_mean_mode {
                t_span[s] - t_span[s + 1]
            } else {
                0.0_f32
            };
            append_sinusoidal_emb(t, h, 1000.0, &mut sin_t_host);
            append_sinusoidal_emb(dt, h, 1000.0, &mut sin_dt_host);
        }

        let sin_t_buf = gpu.buffer_from_f32_as_bf16(&sin_t_host)?;
        let sin_dt_buf = gpu.buffer_from_f32_as_bf16(&sin_dt_host)?;
        let mid_buf = gpu.alloc_buffer(n_steps * h * 2)?;
        let dt_out_buf = gpu.alloc_buffer(n_steps * h * 2)?;

        let batch = gpu.begin_batch()?;
        // t_emb = time_mlp(sin(t))
        self.time_mlp.linear_1.forward(
            gpu,
            &batch,
            sin_t_buf.as_slice(),
            mid_buf.as_slice(),
            n_steps,
        )?;
        gpu.bf16()
            .silu_bf16(&batch, mid_buf.as_slice(), mid_buf.as_slice(), n_steps * h)?;
        self.time_mlp.linear_2.forward(
            gpu,
            &batch,
            mid_buf.as_slice(),
            scratch.t_emb_table.as_slice(),
            n_steps,
        )?;
        // dt_emb = delta_time_mlp(sin(dt))
        self.delta_time_mlp.linear_1.forward(
            gpu,
            &batch,
            sin_dt_buf.as_slice(),
            mid_buf.as_slice(),
            n_steps,
        )?;
        gpu.bf16()
            .silu_bf16(&batch, mid_buf.as_slice(), mid_buf.as_slice(), n_steps * h)?;
        self.delta_time_mlp.linear_2.forward(
            gpu,
            &batch,
            mid_buf.as_slice(),
            dt_out_buf.as_slice(),
            n_steps,
        )?;
        // t_emb_table += dt_emb
        gpu.bf16().add_scaled_bf16(
            &batch,
            scratch.t_emb_table.as_slice(),
            dt_out_buf.as_slice(),
            scratch.t_emb_table.as_slice(),
            1.0,
            n_steps * h,
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Encodes ALL active Euler ODE steps for one acoustic patch directly into `batch` (or two
    /// zero-sync chained batches when > 20 steps so each stays under `tensa-cuda`
    /// `MAX_GRAPH_LAUNCHES = 4,096` for automatic single-`cuGraphLaunch` capture!).
    ///
    /// Expects `scratch.x_f32` / `scratch.x_bf16` seeded with initial Gaussian noise and
    /// `scratch.hist_noise_f32` seeded with per-patch history noise. On completion, `scratch.x_f32`
    /// and `scratch.x_bf16` hold the denoised patch `[patch_size, feat_dim]`.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on dispatch error.
    pub fn solve_euler_into_batch(
        &self,
        gpu: &GroovaGpu,
        batch: &ScopedBatch,
        scratch: &FlowDiTScratch,
        mu_bf16: BufferSlice<'_>,
        t_span: &[f32],
        opts: CfmSolveOptions,
    ) -> Result<()> {
        self.solve_euler_step_range(
            gpu,
            batch,
            scratch,
            mu_bf16,
            t_span,
            opts,
            1,
            opts.n_timesteps,
            true,
        )
    }

    /// Encodes ODE steps `step_start..=step_end` (1-indexed) into `batch`, enabling callers to
    /// split long 40-step trajectories across two async-chained batches each under `tensa-cuda`
    /// `MAX_GRAPH_LAUNCHES = 4,096` with zero intermediate host synchronization.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_euler_step_range(
        &self,
        gpu: &GroovaGpu,
        batch: &ScopedBatch,
        scratch: &FlowDiTScratch,
        mu_bf16: BufferSlice<'_>,
        t_span: &[f32],
        opts: CfmSolveOptions,
        step_start: usize,
        step_end: usize,
        reset_apg_momentum: bool,
    ) -> Result<()> {
        let total_steps = opts.n_timesteps;
        let cond_len = self.cfg.cond_history_patches * self.patch_size;
        let mu_tokens = 2usize;
        let seq_len = mu_tokens + 1 + cond_len + self.patch_size;
        let h = self.cfg.hidden_dim;
        let hd = self.cfg.resolved_head_dim();
        let ffn = self.cfg.ffn_dim;
        let patch_elems = self.patch_size * self.feat_dim;
        let cond_start = mu_tokens + 1;
        let cond_end = cond_start + cond_len;

        let last_cfg_step = if opts.apg_switch_ratio >= 1.0 {
            total_steps
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let s = ((total_steps as f32) * opts.apg_switch_ratio) as usize;
            s
        };
        let last_cfg_active_step = if opts.cfg_end_ratio >= 1.0 {
            total_steps
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let s = ((total_steps as f32) * opts.cfg_end_ratio).ceil() as usize;
            s.clamp(1, total_steps)
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let zero_init_steps = (((t_span.len() as f32) * 0.04) as usize).max(1);
        let first_active_step = if opts.use_cfg_zero_star {
            zero_init_steps + 1
        } else {
            1
        };
        let cache_start = self.cfg.cond_free_layers;
        let cache_end = self.layers.len().saturating_sub(1);
        let cache_eligible = opts.dit_cache_stride > 1 && self.layers.len() >= cache_start + 3;

        if reset_apg_momentum && last_cfg_step < total_steps {
            gpu.zero_f32(batch, scratch.apg_mom_f32.as_slice(), patch_elems);
        }

        for step in step_start..=step_end.min(total_steps) {
            if opts.use_cfg_zero_star && step <= zero_init_steps {
                continue;
            }
            let step_idx = step - 1;
            let t_val = t_span[step_idx];
            let dt = t_span[step_idx] - t_span[step];
            let cfg_active = step <= last_cfg_active_step;
            let batch_size = if cfg_active { 2usize } else { 1usize };
            let active_rows = batch_size * seq_len;

            // Reuse cached deep layers (`cache_start..cache_end`) only in the smooth mid-ODE
            // interior, never on the first 2 active steps, final 2 steps, or right after a
            // `B=2 -> B=1` transition so cached shapes match 100%.
            let use_cached_deep = cache_eligible
                && step >= first_active_step + 2
                && step + 2 <= total_steps
                && step != last_cfg_active_step + 1
                && !(step - first_active_step).is_multiple_of(opts.dit_cache_stride);
            let record_cached_deep = cache_eligible && !use_cached_deep && step + 2 <= total_steps;

            // 1. History conditioning noise + in_proj + cond_proj + token pack (`B=2` or `B=1`)
            gpu.history_noise_bf16(
                batch,
                scratch.cond_f32.as_slice(),
                scratch.hist_noise_f32.as_slice(),
                scratch.cond_mask_u8.as_slice(),
                self.hist_mean.as_slice(),
                self.hist_std.as_slice(),
                scratch.cond_noisy_bf16.as_slice(),
                cond_len,
                self.feat_dim,
                t_val,
                self.cfg.cfm_config.history_noise_amax,
                self.cfg.cfm_config.history_noise_enabled,
            );
            self.in_proj.forward(
                gpu,
                batch,
                scratch.x_bf16.as_slice(),
                scratch.x_proj.as_slice(),
                self.patch_size,
            )?;
            self.cond_proj.forward(
                gpu,
                batch,
                scratch.cond_noisy_bf16.as_slice(),
                scratch.cond_proj.as_slice(),
                cond_len,
            )?;
            gpu.pack_dit_cfg_bf16(
                batch,
                mu_bf16,
                scratch.t_emb_table.as_slice(),
                scratch.cond_proj.as_slice(),
                scratch.x_proj.as_slice(),
                scratch.hidden.as_slice(),
                mu_tokens,
                cond_len,
                self.patch_size,
                h,
                step_idx,
                batch_size,
            );

            // 2. 16 MiniCPM4 DiT Transformer layers (fused QKV + fused GateUp + fused RoPE+SDPA
            //    + optional deep-layer residual reuse)
            let active_elems = active_rows * h;
            let mut use_cached_delta_next = false;
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                if use_cached_deep && layer_idx >= cache_start && layer_idx < cache_end {
                    if layer_idx == cache_start {
                        gpu.bf16().add_scaled_bf16(
                            batch,
                            scratch.hidden.as_slice(),
                            scratch.delta.as_slice(),
                            scratch.hidden.as_slice(),
                            1.0,
                            active_elems,
                        )?;
                        use_cached_delta_next = true;
                    }
                    continue;
                }
                if record_cached_deep && layer_idx == cache_start {
                    gpu.bf16().add_scaled_bf16(
                        batch,
                        scratch.hidden.as_slice(),
                        scratch.delta.as_slice(),
                        scratch.mid_save.as_slice(),
                        1.0,
                        active_elems,
                    )?;
                }
                if record_cached_deep && layer_idx == cache_end {
                    gpu.bf16().add_scaled_bf16(
                        batch,
                        scratch.hidden.as_slice(),
                        scratch.delta.as_slice(),
                        scratch.cached_deep_delta.as_slice(),
                        1.0,
                        active_elems,
                    )?;
                    gpu.bf16().add_scaled_bf16(
                        batch,
                        scratch.cached_deep_delta.as_slice(),
                        scratch.mid_save.as_slice(),
                        scratch.cached_deep_delta.as_slice(),
                        -1.0,
                        active_elems,
                    )?;
                }

                if layer_idx == 0 {
                    gpu.bf16().rmsnorm_bf16(
                        batch,
                        scratch.hidden.as_slice(),
                        &layer.input_norm,
                        scratch.norm_out.as_slice(),
                        active_rows,
                        h,
                        1e-6,
                    )?;
                } else {
                    let res_in = if use_cached_delta_next {
                        use_cached_delta_next = false;
                        scratch.cached_deep_delta.as_slice()
                    } else {
                        scratch.delta.as_slice()
                    };
                    gpu.bf16().add_rmsnorm_bf16(
                        batch,
                        scratch.hidden.as_slice(),
                        res_in,
                        &layer.input_norm,
                        scratch.hidden.as_slice(),
                        scratch.norm_out.as_slice(),
                        1.0,
                        active_rows,
                        h,
                        1e-6,
                    )?;
                }

                layer.qkv_proj.forward(
                    gpu,
                    batch,
                    scratch.norm_out.as_slice(),
                    scratch.qkv.as_slice(),
                    active_rows,
                )?;
                let cond_free_range = if layer_idx < self.cfg.cond_free_layers {
                    Some((cond_start, cond_end))
                } else {
                    None
                };
                if seq_len <= 32 {
                    gpu.fused_rope_dit_sdpa_bf16(
                        batch,
                        scratch.qkv.as_slice(),
                        self.rope.cos.as_slice(),
                        self.rope.sin.as_slice(),
                        scratch.attn_out.as_slice(),
                        batch_size,
                        seq_len,
                        self.cfg.num_heads,
                        hd,
                        cond_free_range,
                    );
                } else {
                    gpu.split_qkv_rope_kv_bf16(
                        batch,
                        scratch.qkv.as_slice(),
                        scratch.q.as_slice(),
                        scratch.k.as_slice(),
                        scratch.v.as_slice(),
                        self.rope.cos.as_slice(),
                        self.rope.sin.as_slice(),
                        None,
                        batch_size,
                        seq_len,
                        self.cfg.num_heads,
                        self.cfg.num_heads,
                        hd,
                        0,
                        true,
                        false,
                    );
                    gpu.dit_sdpa_bf16(
                        batch,
                        scratch.q.as_slice(),
                        scratch.k.as_slice(),
                        scratch.v.as_slice(),
                        scratch.attn_out.as_slice(),
                        batch_size,
                        seq_len,
                        self.cfg.num_heads,
                        hd,
                        cond_free_range,
                    );
                }
                layer.o_proj.forward(
                    gpu,
                    batch,
                    scratch.attn_out.as_slice(),
                    scratch.delta.as_slice(),
                    active_rows,
                )?;
                gpu.bf16().add_rmsnorm_bf16(
                    batch,
                    scratch.hidden.as_slice(),
                    scratch.delta.as_slice(),
                    &layer.post_attn_norm,
                    scratch.hidden.as_slice(),
                    scratch.norm_out.as_slice(),
                    1.0,
                    active_rows,
                    h,
                    1e-6,
                )?;
                layer.gate_up_proj.forward(
                    gpu,
                    batch,
                    scratch.norm_out.as_slice(),
                    scratch.gate_up.as_slice(),
                    active_rows,
                )?;
                gpu.bf16().swiglu_split_bf16(
                    batch,
                    scratch.gate_up.as_slice(),
                    scratch.swiglu.as_slice(),
                    active_rows,
                    ffn,
                )?;
                layer.down_proj.forward(
                    gpu,
                    batch,
                    scratch.swiglu.as_slice(),
                    scratch.delta.as_slice(),
                    active_rows,
                )?;
            }

            // 3. Final norm -> slice tail patch_size tokens -> out_proj -> fused CFM/APG/AB2 step
            gpu.bf16().add_rmsnorm_bf16(
                batch,
                scratch.hidden.as_slice(),
                scratch.delta.as_slice(),
                &self.final_norm,
                scratch.hidden.as_slice(),
                scratch.norm_out.as_slice(),
                1.0,
                active_rows,
                h,
                1e-6,
            )?;
            gpu.slice_dit_tail_bf16(
                batch,
                scratch.norm_out.as_slice(),
                scratch.tail_hidden.as_slice(),
                seq_len,
                self.patch_size,
                h,
                batch_size,
            );
            self.out_proj.forward(
                gpu,
                batch,
                scratch.tail_hidden.as_slice(),
                scratch.pred_both.as_slice(),
                batch_size * self.patch_size,
            )?;

            let mode = if !cfg_active {
                CfmStepMode::UncondFree
            } else if step > last_cfg_step {
                CfmStepMode::Apg
            } else if opts.use_cfg_zero_star {
                CfmStepMode::CfgZeroStar
            } else {
                CfmStepMode::StandardCfg
            };
            let ab2_coef = if opts.ode_solver == OdeSolver::Ab2 && step > first_active_step {
                let prev_dt = (t_span[step - 2] - t_span[step - 1]).max(1e-6);
                (dt / (2.0 * prev_dt)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            gpu.cfm_step_f32(
                batch,
                scratch.pred_both.as_slice(),
                scratch.x_f32.as_slice(),
                scratch.x_bf16.as_slice(),
                scratch.apg_mom_f32.as_slice(),
                scratch.prev_v_f32.as_slice(),
                patch_elems,
                mode,
                dt,
                opts.cfg_value,
                opts.apg_momentum,
                opts.apg_eta,
                opts.apg_norm_threshold,
                ab2_coef,
            );
        }
        Ok(())
    }
}

/// Computes `SinusoidalPosEmb` matching `groova/model/flow_head.py`.
pub fn append_sinusoidal_emb(x: f32, dim: usize, scale: f32, out: &mut Vec<f32>) {
    let half_dim = dim / 2;
    let factor = (10_000.0_f64).ln() / ((half_dim - 1) as f64);
    for i in 0..half_dim {
        let freq = (-(i as f64) * factor).exp();
        let angle = f64::from(scale) * f64::from(x) * freq;
        #[allow(clippy::cast_possible_truncation)]
        out.push(angle.sin() as f32);
    }
    for i in 0..half_dim {
        let freq = (-(i as f64) * factor).exp();
        let angle = f64::from(scale) * f64::from(x) * freq;
        #[allow(clippy::cast_possible_truncation)]
        out.push(angle.cos() as f32);
    }
}
