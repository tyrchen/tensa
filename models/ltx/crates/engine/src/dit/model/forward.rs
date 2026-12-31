//! Single-step denoising orchestration (`forward_step*`) on [`LtxDitModel`].

use half::bf16;

use super::{DitOutput, DitWorkspace, FrameConditioningTimestep, LtxDitModel};
use crate::{
    core::{AudioLatentShape, VideoLatentShape},
    dit::DitError,
    metal_runtime::{InflightBatch, MetalBuffer},
};

impl LtxDitModel {
    /// Executes a single denoising step through all 48 Dual-Stream `BasicAVTransformerBlock`s
    /// using a freshly allocated [`DitWorkspace`]. Prefer [`Self::create_workspace`] +
    /// [`Self::forward_step_with_workspace`] across multi-step denoising loops.
    ///
    /// # Errors
    /// Returns [`DitError`] if shapes disagree or GPU execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step(
        &self,
        video_latents: &[f32],
        video_shape: VideoLatentShape,
        audio_latents: Option<&[f32]>,
        audio_shape: Option<AudioLatentShape>,
        video_ctx: &MetalBuffer,
        audio_ctx: Option<&MetalBuffer>,
        text_len: usize,
        sigma: f64,
        frame_rate: f64,
    ) -> Result<DitOutput, DitError> {
        let mut ws = self.create_workspace(
            video_shape,
            if audio_latents.is_some() && audio_ctx.is_some() {
                audio_shape
            } else {
                None
            },
            text_len,
            frame_rate,
        )?;
        self.forward_step_with_workspace(
            &mut ws,
            video_latents,
            audio_latents,
            video_ctx,
            audio_ctx,
            sigma,
        )
    }

    /// Executes a single denoising step reusing a pre-allocated [`DitWorkspace`]:
    /// - Zero per-step `MTLBuffer` allocations (single packed modulation write)
    /// - Cached RoPE tables
    /// - Pipelined async `InflightBatch` submission with dual ping-pong `ScratchArena`s
    ///
    /// # Errors
    /// Returns [`DitError`] if shapes disagree or GPU execution fails.
    #[allow(clippy::too_many_lines)]
    pub fn forward_step_with_workspace(
        &self,
        ws: &mut DitWorkspace,
        video_latents: &[f32],
        audio_latents: Option<&[f32]>,
        video_ctx: &MetalBuffer,
        audio_ctx: Option<&MetalBuffer>,
        sigma: f64,
    ) -> Result<DitOutput, DitError> {
        self.forward_step_with_workspace_conditioned(
            ws,
            video_latents,
            audio_latents,
            video_ctx,
            audio_ctx,
            sigma,
            None,
        )
    }

    /// Executes a single denoising step through all 48 Dual-Stream `BasicAVTransformerBlock`s
    /// with optional per-frame I2V conditioning timestep overrides.
    ///
    /// # Errors
    /// Returns [`DitError`] if shapes disagree or GPU execution fails.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn forward_step_with_workspace_conditioned(
        &self,
        ws: &mut DitWorkspace,
        video_latents: &[f32],
        audio_latents: Option<&[f32]>,
        video_ctx: &MetalBuffer,
        audio_ctx: Option<&MetalBuffer>,
        sigma: f64,
        frame_cond: Option<FrameConditioningTimestep>,
    ) -> Result<DitOutput, DitError> {
        let video_shape = ws.video_shape;
        let v_tokens = video_shape.num_tokens();
        let v_dim = self.config.video_dim();
        let a_dim = self.config.audio_dim();
        let eps = self.config.norm_eps;

        if video_latents.len() != v_tokens * self.config.in_channels {
            return Err(DitError::Config(format!(
                "video_latents len {} != expected {}",
                video_latents.len(),
                v_tokens * self.config.in_channels
            )));
        }
        let run_audio = ws.run_audio && audio_latents.is_some() && audio_ctx.is_some();
        let a_tokens = ws.audio_shape.map_or(0, |s| s.num_tokens());
        if run_audio && let Some(a_lat) = audio_latents {
            let expected_a = a_tokens * self.config.audio_out_channels;
            if a_lat.len() != expected_a {
                return Err(DitError::Config(format!(
                    "audio_latents len {} != expected {expected_a}",
                    a_lat.len()
                )));
            }
        }

        // 1. Evaluate AdaLN MLPs on CPU and pack ALL 48 blocks + final norm into `ws.mod_pack`.
        let packed = self.pack_step_modulations(ws, sigma, frame_cond, run_audio)?;

        // 2. Patchify input latents to hidden states on GPU (committed asynchronously in FIFO
        //    order).
        let vx_in_bf16: Vec<bf16> = video_latents.iter().map(|&v| bf16::from_f32(v)).collect();
        ws.vx_in.write_slice(0, &vx_in_bf16)?;
        if let (Some(a_lat), Some(ax_in)) = (audio_latents.filter(|_| run_audio), ws.ax_in.as_mut())
        {
            let ax_in_bf16: Vec<bf16> = a_lat.iter().map(|&v| bf16::from_f32(v)).collect();
            ax_in.write_slice(0, &ax_in_bf16)?;
        }

        ws.patch_arena.reset();
        let patch_inflight = {
            let b = self.ctx.begin_unretained_batch()?;
            self.ops.linear(
                &b,
                &ws.patch_arena,
                ws.vx_in.as_slice(),
                &self.patchify_proj,
                ws.vx.as_slice(),
                v_tokens,
            )?;
            if let Some(kf_emb) = &self.keyframes_abs_pos_embedding {
                let first_frame_tokens = video_shape.height * video_shape.width;
                self.ops.barrier(&b);
                self.ops.add_broadcast_row(
                    &b,
                    ws.vx.as_slice(),
                    kf_emb.as_slice(),
                    first_frame_tokens,
                    v_dim,
                )?;
            }
            if let (Some(ax_in), Some(ax_buf)) =
                (ws.ax_in.as_ref().filter(|_| run_audio), ws.ax.as_ref())
            {
                self.ops.linear(
                    &b,
                    &ws.patch_arena,
                    ax_in.as_slice(),
                    &self.audio_patchify_proj,
                    ax_buf.as_slice(),
                    a_tokens,
                )?;
            }
            b.commit_async()
        };

        let v_bytes = v_dim * 2;
        let a_bytes = a_dim * 2;

        // 3. Execute 48 dual-stream blocks with dual ping-pong ScratchArenas & async pipelining.
        let mut inflight: [Option<InflightBatch>; 2] = [None, None];
        for (blk_idx, (blk, mo)) in self
            .blocks
            .iter()
            .zip(packed.blk_offsets.iter())
            .enumerate()
        {
            let cmo = packed.cond_blk_offsets.as_ref().map(|v| &v[blk_idx]);
            let slot = blk_idx & 1;
            if let Some(prev) = inflight[slot].take() {
                prev.wait()?;
            }
            let arena = &ws.arenas[slot];
            arena.reset();
            let batch = self.ctx.begin_unretained_batch()?;

            self.encode_transformer_block(
                &batch,
                arena,
                ws,
                blk,
                mo,
                cmo,
                &packed.v_segments,
                video_ctx,
                audio_ctx,
                v_tokens,
                a_tokens,
            )?;

            inflight[slot] = Some(batch.commit_async());
        }

        // Wait for patchify and the final two pipelined blocks before final output projection.
        patch_inflight.wait()?;
        for slot in &mut inflight {
            if let Some(prev) = slot.take() {
                prev.wait()?;
            }
        }

        // 4. Final Output Norm (LayerNorm) + AdaLN + `proj_out` -> FP32 velocity.
        {
            let arena = &ws.arenas[0];
            arena.reset();
            let b = self.ctx.begin_unretained_batch()?;
            let norm_v = arena.alloc_elems::<bf16>(v_tokens * v_dim)?;
            for &(tok0, ntok, is_cond) in &packed.v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let (sc_off, sh_off) = if is_cond {
                    (packed.cond_v_out_scale_off, packed.cond_v_out_shift_off)
                } else {
                    (packed.v_out_scale_off, packed.v_out_shift_off)
                };
                self.ops.layernorm_adaln(
                    &b,
                    ws.vx.subslice(off, len)?,
                    ws.mod_pack.subslice(sc_off, v_bytes)?,
                    ws.mod_pack.subslice(sh_off, v_bytes)?,
                    norm_v.subslice(off, len)?,
                    ntok,
                    v_dim,
                    eps,
                )?;
            }
            self.ops.barrier(&b);
            self.ops.linear(
                &b,
                arena,
                norm_v,
                &self.proj_out,
                ws.v_vel_bf16.as_slice(),
                v_tokens,
            )?;

            if run_audio
                && let (Some(ax_buf), Some(a_vel_buf)) = (ws.ax.as_ref(), ws.a_vel_bf16.as_ref())
            {
                let norm_a = arena.alloc_elems::<bf16>(a_tokens * a_dim)?;
                self.ops.layernorm_adaln(
                    &b,
                    ax_buf.as_slice(),
                    ws.mod_pack.subslice(packed.a_out_scale_off, a_bytes)?,
                    ws.mod_pack.subslice(packed.a_out_shift_off, a_bytes)?,
                    norm_a,
                    a_tokens,
                    a_dim,
                    eps,
                )?;
                self.ops.barrier(&b);
                self.ops.linear(
                    &b,
                    arena,
                    norm_a,
                    &self.audio_proj_out,
                    a_vel_buf.as_slice(),
                    a_tokens,
                )?;
            }
            b.commit_and_wait()?;
        }

        let video_velocity: Vec<f32> = ws
            .v_vel_bf16
            .read_vec::<bf16>(0, v_tokens * self.config.out_channels)?
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let audio_velocity = if run_audio {
            match ws.a_vel_bf16.as_ref() {
                Some(buf) => Some(
                    buf.read_vec::<bf16>(0, a_tokens * self.config.audio_out_channels)?
                        .into_iter()
                        .map(bf16::to_f32)
                        .collect(),
                ),
                None => None,
            }
        } else {
            None
        };

        Ok(DitOutput {
            video_velocity,
            audio_velocity,
        })
    }
}
