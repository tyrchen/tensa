//! Reusable per-stage GPU workspace (`DitWorkspace`) and workspace allocation (`clade:DES-421`).

use super::LtxDitModel;
use crate::{
    core::{
        AudioLatentShape, AudioPatchifier, VideoLatentShape, VideoPatchifier,
        precompute_1d_split_rope, precompute_3d_split_rope,
    },
    dit::DitError,
    metal_runtime::{MetalBuffer, ScratchArena},
};

/// Pre-allocated per-stage DiT GPU workspace caching RoPE tables, persistent latent/hidden
/// buffers, a single reusable modulation pack buffer (zero per-step `MTLBuffer` allocations),
/// and dual ping-pong [`ScratchArena`]s for pipelined async block execution (`clade:DES-421`).
pub struct DitWorkspace {
    pub(super) video_shape: VideoLatentShape,
    pub(super) audio_shape: Option<AudioLatentShape>,
    pub(super) text_len: usize,
    pub(super) run_audio: bool,
    pub(super) v_cos: MetalBuffer,
    pub(super) v_sin: MetalBuffer,
    pub(super) v_ca_cos: Option<MetalBuffer>,
    pub(super) v_ca_sin: Option<MetalBuffer>,
    pub(super) a_cos: Option<MetalBuffer>,
    pub(super) a_sin: Option<MetalBuffer>,
    pub(super) vx_in: MetalBuffer,
    pub(super) vx: MetalBuffer,
    pub(super) vx_pre_av: MetalBuffer,
    pub(super) ax_in: Option<MetalBuffer>,
    pub(super) ax: Option<MetalBuffer>,
    pub(super) ax_pre_av: Option<MetalBuffer>,
    pub(super) v_vel_bf16: MetalBuffer,
    pub(super) a_vel_bf16: Option<MetalBuffer>,
    pub(super) mod_pack: MetalBuffer,
    pub(super) patch_arena: ScratchArena,
    pub(super) arenas: [ScratchArena; 2],
}

impl std::fmt::Debug for DitWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DitWorkspace")
            .field("video_shape", &self.video_shape)
            .field("audio_shape", &self.audio_shape)
            .field("text_len", &self.text_len)
            .field("run_audio", &self.run_audio)
            .finish()
    }
}

impl LtxDitModel {
    /// Allocates a reusable [`DitWorkspace`] for a full denoising stage (Stage 1 or Stage 2),
    /// precomputing 3D/1D Split-RoPE tables once and pre-allocating activation, modulation-pack,
    /// and dual ping-pong [`ScratchArena`] buffers (`clade:DES-421` P0.3).
    ///
    /// # Errors
    /// Returns [`DitError`] if RoPE shapes or GPU allocations fail.
    pub fn create_workspace(
        &self,
        video_shape: VideoLatentShape,
        audio_shape: Option<AudioLatentShape>,
        text_len: usize,
        frame_rate: f64,
    ) -> Result<DitWorkspace, DitError> {
        let v_tokens = video_shape.num_tokens();
        let v_dim = self.config.video_dim();
        let a_dim = self.config.audio_dim();
        let run_audio = audio_shape.is_some();
        let a_tokens = audio_shape.map_or(0, |s| s.num_tokens());

        let v_positions = VideoPatchifier::new(frame_rate).build_positions(video_shape);
        let v_max = [
            self.config
                .positional_embedding_max_pos
                .first()
                .copied()
                .unwrap_or(20.0),
            self.config
                .positional_embedding_max_pos
                .get(1)
                .copied()
                .unwrap_or(2048.0),
            self.config
                .positional_embedding_max_pos
                .get(2)
                .copied()
                .unwrap_or(2048.0),
        ];
        let v_rope = precompute_3d_split_rope(
            &v_positions,
            self.config.positional_embedding_theta,
            v_max,
            v_dim,
        )?;
        let v_cos = self.ctx.buffer_from_slice(&v_rope.cos)?;
        let v_sin = self.ctx.buffer_from_slice(&v_rope.sin)?;

        let a_max = self
            .config
            .audio_positional_embedding_max_pos
            .first()
            .copied()
            .unwrap_or(20.0);
        let (v_ca_cos, v_ca_sin, a_cos, a_sin) = if let Some(a_sh) = audio_shape {
            let v_t_only: Vec<f64> = v_positions.iter().map(|p| p[0]).collect();
            let v_ca_rope = precompute_1d_split_rope(
                &v_t_only,
                self.config.positional_embedding_theta,
                a_max,
                a_dim,
            )?;
            let a_positions = AudioPatchifier::default().build_positions(a_sh);
            let a_rope = precompute_1d_split_rope(
                &a_positions,
                self.config.positional_embedding_theta,
                a_max,
                a_dim,
            )?;
            (
                Some(self.ctx.buffer_from_slice(&v_ca_rope.cos)?),
                Some(self.ctx.buffer_from_slice(&v_ca_rope.sin)?),
                Some(self.ctx.buffer_from_slice(&a_rope.cos)?),
                Some(self.ctx.buffer_from_slice(&a_rope.sin)?),
            )
        } else {
            (None, None, None, None)
        };

        let vx_in = self
            .ctx
            .alloc_buffer(v_tokens * self.config.in_channels * 2)?;
        let vx = self.ctx.alloc_buffer(v_tokens * v_dim * 2)?;
        let vx_pre_av = self.ctx.alloc_buffer(v_tokens * v_dim * 2)?;
        let v_vel_bf16 = self
            .ctx
            .alloc_buffer(v_tokens * self.config.out_channels * 2)?;

        let (ax_in, ax, ax_pre_av, a_vel_bf16) = if run_audio {
            (
                Some(self.ctx.alloc_buffer(a_tokens * 128 * 2)?),
                Some(self.ctx.alloc_buffer(a_tokens * a_dim * 2)?),
                Some(self.ctx.alloc_buffer(a_tokens * a_dim * 2)?),
                Some(
                    self.ctx
                        .alloc_buffer(a_tokens * self.config.audio_out_channels * 2)?,
                ),
            )
        } else {
            (None, None, None, None)
        };

        // Modulation pack size: per block = 11*v_dim + (if audio: 11*a_dim + 5*v_dim + 5*a_dim)
        // plus optional conditioned-frame video slot (9*v_dim + if audio: 5*v_dim), and final
        // output norm = 2*v_dim (+ 2*v_dim for conditioned slot) + (if audio: 2*a_dim).
        let per_blk_elems = 20 * v_dim
            + if run_audio {
                16 * a_dim + 10 * v_dim
            } else {
                0
            };
        let final_elems = 4 * v_dim + if run_audio { 2 * a_dim } else { 0 };
        let mod_pack_bytes = (self.blocks.len() * per_blk_elems + final_elems) * 2;
        let mod_pack = self.ctx.alloc_buffer(mod_pack_bytes.max(64))?;

        let v_ff = self
            .blocks
            .first()
            .map_or(v_dim * 4, |b| b.ff_in.out_features());
        let a_ff = self
            .blocks
            .first()
            .map_or(a_dim * 4, |b| b.audio_ff_in.out_features());
        let max_ctx_elems = text_len * v_dim * 2;
        let arena_bytes = (v_tokens * (v_dim * 28 + v_ff * 4)
            + a_tokens * (a_dim * 28 + a_ff * 4)
            + max_ctx_elems * 10)
            * 2
            + 32 * 1024 * 1024;
        let arenas = [
            ScratchArena::new(&self.ctx, arena_bytes)?,
            ScratchArena::new(&self.ctx, arena_bytes)?,
        ];
        let patch_arena = ScratchArena::new(&self.ctx, 1024 * 1024)?;

        Ok(DitWorkspace {
            video_shape,
            audio_shape,
            text_len,
            run_audio,
            v_cos,
            v_sin,
            v_ca_cos,
            v_ca_sin,
            a_cos,
            a_sin,
            vx_in,
            vx,
            vx_pre_av,
            ax_in,
            ax,
            ax_pre_av,
            v_vel_bf16,
            a_vel_bf16,
            mod_pack,
            patch_arena,
            arenas,
        })
    }
}
