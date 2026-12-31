//! Per-step AdaLN modulation table evaluation and single-buffer BF16 packing for all 48 blocks
//! plus optional per-frame I2V conditioning slots.

use super::{DitWorkspace, FrameConditioningTimestep, LtxDitModel};
use crate::dit::{DitError, adaln::pack_mod_vec};

pub(super) struct VideoCondModOffsets {
    pub(super) v_shift_msa: usize,
    pub(super) v_scale_msa: usize,
    pub(super) v_gate_msa: usize,
    pub(super) v_shift_mlp: usize,
    pub(super) v_scale_mlp: usize,
    pub(super) v_gate_mlp: usize,
    pub(super) v_q_shift: usize,
    pub(super) v_q_scale: usize,
    pub(super) v_ca_gate: usize,
    pub(super) v_a2v_sc: usize,
    pub(super) v_a2v_sh: usize,
    pub(super) a2v_gate: usize,
    pub(super) v_v2a_sc: usize,
    pub(super) v_v2a_sh: usize,
}

pub(super) struct BlockModOffsets {
    pub(super) v_shift_msa: usize,
    pub(super) v_scale_msa: usize,
    pub(super) v_gate_msa: usize,
    pub(super) v_shift_mlp: usize,
    pub(super) v_scale_mlp: usize,
    pub(super) v_gate_mlp: usize,
    pub(super) v_q_shift: usize,
    pub(super) v_q_scale: usize,
    pub(super) v_ca_gate: usize,
    pub(super) v_k_shift: usize,
    pub(super) v_k_scale: usize,
    pub(super) audio: Option<AudioBlockModOffsets>,
}

pub(super) struct AudioBlockModOffsets {
    pub(super) a_shift_msa: usize,
    pub(super) a_scale_msa: usize,
    pub(super) a_gate_msa: usize,
    pub(super) a_shift_mlp: usize,
    pub(super) a_scale_mlp: usize,
    pub(super) a_gate_mlp: usize,
    pub(super) a_q_shift: usize,
    pub(super) a_q_scale: usize,
    pub(super) a_ca_gate: usize,
    pub(super) a_k_shift: usize,
    pub(super) a_k_scale: usize,
    pub(super) v_a2v_sc: usize,
    pub(super) v_a2v_sh: usize,
    pub(super) a_a2v_sc: usize,
    pub(super) a_a2v_sh: usize,
    pub(super) a2v_gate: usize,
    pub(super) v_v2a_sc: usize,
    pub(super) v_v2a_sh: usize,
    pub(super) a_v2a_sc: usize,
    pub(super) a_v2a_sh: usize,
    pub(super) v2a_gate: usize,
}

pub(super) struct PackedModulations {
    pub(super) blk_offsets: Vec<BlockModOffsets>,
    pub(super) cond_blk_offsets: Option<Vec<VideoCondModOffsets>>,
    pub(super) v_out_shift_off: usize,
    pub(super) v_out_scale_off: usize,
    pub(super) cond_v_out_shift_off: usize,
    pub(super) cond_v_out_scale_off: usize,
    pub(super) a_out_shift_off: usize,
    pub(super) a_out_scale_off: usize,
    pub(super) v_segments: Vec<(usize, usize, bool)>,
}

impl LtxDitModel {
    /// Evaluates AdaLN MLPs on CPU (FP32, < 0.2 ms), packs all 48 blocks + optional conditioned
    /// frame slots + final output norm into ONE contiguous BF16 host buffer, uploads into
    /// `ws.mod_pack`, and returns byte offsets + contiguous video token segments.
    #[allow(clippy::too_many_lines)]
    pub(super) fn pack_step_modulations(
        &self,
        ws: &mut DitWorkspace,
        sigma: f64,
        frame_cond: Option<FrameConditioningTimestep>,
        run_audio: bool,
    ) -> Result<PackedModulations, DitError> {
        let video_shape = ws.video_shape;
        let v_tokens = video_shape.num_tokens();
        let v_dim = self.config.video_dim();
        let a_dim = self.config.audio_dim();

        let t_scaled = sigma * self.config.timestep_scale_multiplier;
        let t_ca_scaled = sigma * self.config.av_ca_timestep_scale_multiplier;
        let (v_ada_proj, v_t_emb) = self.adaln_single.forward(t_scaled);
        let (v_prompt_ada, _) = self.prompt_adaln_single.forward(t_scaled);
        let (a_ada_proj, a_t_emb) = self.audio_adaln_single.forward(t_scaled);
        let (a_prompt_ada, _) = self.audio_prompt_adaln_single.forward(t_scaled);
        let (av_v_ss_ada, _) = self.av_ca_video_ss_adaln.forward(t_scaled);
        let (av_a_ss_ada, _) = self.av_ca_audio_ss_adaln.forward(t_scaled);
        let (av_a2v_gate_ada, _) = self.av_ca_a2v_gate_adaln.forward(t_ca_scaled);
        let (av_v2a_gate_ada, _) = self.av_ca_v2a_gate_adaln.forward(t_ca_scaled);

        let mut host_pack = Vec::with_capacity(ws.mod_pack.byte_len() / 2);
        let mut blk_offsets = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let v_shift_msa = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                0,
                v_dim,
            );
            let v_scale_msa = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                1,
                v_dim,
            );
            let v_gate_msa = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                2,
                v_dim,
            );
            let v_shift_mlp = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                3,
                v_dim,
            );
            let v_scale_mlp = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                4,
                v_dim,
            );
            let v_gate_mlp = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                5,
                v_dim,
            );
            let v_q_shift = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                6,
                v_dim,
            );
            let v_q_scale = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                7,
                v_dim,
            );
            let v_ca_gate = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                8,
                v_dim,
            );
            let v_k_shift = pack_mod_vec(
                &mut host_pack,
                &blk.prompt_scale_shift_table,
                &v_prompt_ada,
                0,
                v_dim,
            );
            let v_k_scale = pack_mod_vec(
                &mut host_pack,
                &blk.prompt_scale_shift_table,
                &v_prompt_ada,
                1,
                v_dim,
            );
            let audio = if run_audio {
                Some(AudioBlockModOffsets {
                    a_shift_msa: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        0,
                        a_dim,
                    ),
                    a_scale_msa: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        1,
                        a_dim,
                    ),
                    a_gate_msa: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        2,
                        a_dim,
                    ),
                    a_shift_mlp: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        3,
                        a_dim,
                    ),
                    a_scale_mlp: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        4,
                        a_dim,
                    ),
                    a_gate_mlp: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        5,
                        a_dim,
                    ),
                    a_q_shift: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        6,
                        a_dim,
                    ),
                    a_q_scale: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        7,
                        a_dim,
                    ),
                    a_ca_gate: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        8,
                        a_dim,
                    ),
                    a_k_shift: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_prompt_scale_shift_table,
                        &a_prompt_ada,
                        0,
                        a_dim,
                    ),
                    a_k_scale: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_prompt_scale_shift_table,
                        &a_prompt_ada,
                        1,
                        a_dim,
                    ),
                    v_a2v_sc: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_video,
                        &av_v_ss_ada,
                        0,
                        v_dim,
                    ),
                    v_a2v_sh: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_video,
                        &av_v_ss_ada,
                        1,
                        v_dim,
                    ),
                    a_a2v_sc: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_audio,
                        &av_a_ss_ada,
                        0,
                        a_dim,
                    ),
                    a_a2v_sh: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_audio,
                        &av_a_ss_ada,
                        1,
                        a_dim,
                    ),
                    a2v_gate: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_video[4 * v_dim..],
                        &av_a2v_gate_ada,
                        0,
                        v_dim,
                    ),
                    v_v2a_sc: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_video,
                        &av_v_ss_ada,
                        2,
                        v_dim,
                    ),
                    v_v2a_sh: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_video,
                        &av_v_ss_ada,
                        3,
                        v_dim,
                    ),
                    a_v2a_sc: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_audio,
                        &av_a_ss_ada,
                        2,
                        a_dim,
                    ),
                    a_v2a_sh: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_audio,
                        &av_a_ss_ada,
                        3,
                        a_dim,
                    ),
                    v2a_gate: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_audio[4 * a_dim..],
                        &av_v2a_gate_ada,
                        0,
                        a_dim,
                    ),
                })
            } else {
                None
            };
            blk_offsets.push(BlockModOffsets {
                v_shift_msa,
                v_scale_msa,
                v_gate_msa,
                v_shift_mlp,
                v_scale_mlp,
                v_gate_mlp,
                v_q_shift,
                v_q_scale,
                v_ca_gate,
                v_k_shift,
                v_k_scale,
                audio,
            });
        }
        let v_cat = [v_t_emb.as_slice(), v_t_emb.as_slice()].concat();
        let v_out_shift_off = pack_mod_vec(
            &mut host_pack,
            &self.out_scale_shift_table,
            &v_cat,
            0,
            v_dim,
        );
        let v_out_scale_off = pack_mod_vec(
            &mut host_pack,
            &self.out_scale_shift_table,
            &v_cat,
            1,
            v_dim,
        );
        let (a_out_shift_off, a_out_scale_off) = if run_audio {
            let a_cat = [a_t_emb.as_slice(), a_t_emb.as_slice()].concat();
            (
                pack_mod_vec(
                    &mut host_pack,
                    &self.audio_out_scale_shift_table,
                    &a_cat,
                    0,
                    a_dim,
                ),
                pack_mod_vec(
                    &mut host_pack,
                    &self.audio_out_scale_shift_table,
                    &a_cat,
                    1,
                    a_dim,
                ),
            )
        } else {
            (0, 0)
        };

        // Optional conditioned-frame modulation vectors (exact LTX-2 per-token I2V conditioning).
        let active_cond = frame_cond.filter(|c| c.first_frame || c.last_frame);
        let (cond_blk_offsets, cond_v_out_shift_off, cond_v_out_scale_off) =
            if let Some(fc) = active_cond {
                let tc_scaled = fc.cond_sigma * self.config.timestep_scale_multiplier;
                let tc_ca_scaled = fc.cond_sigma * self.config.av_ca_timestep_scale_multiplier;
                let (cv_ada_proj, cv_t_emb) = self.adaln_single.forward(tc_scaled);
                let (cav_v_ss_ada, _) = self.av_ca_video_ss_adaln.forward(tc_scaled);
                let (cav_a2v_gate_ada, _) = self.av_ca_a2v_gate_adaln.forward(tc_ca_scaled);
                let mut c_offs = Vec::with_capacity(self.blocks.len());
                for blk in &self.blocks {
                    let (v_a2v_sc, v_a2v_sh, a2v_gate, v_v2a_sc, v_v2a_sh) = if run_audio {
                        (
                            pack_mod_vec(
                                &mut host_pack,
                                &blk.scale_shift_table_a2v_ca_video,
                                &cav_v_ss_ada,
                                0,
                                v_dim,
                            ),
                            pack_mod_vec(
                                &mut host_pack,
                                &blk.scale_shift_table_a2v_ca_video,
                                &cav_v_ss_ada,
                                1,
                                v_dim,
                            ),
                            pack_mod_vec(
                                &mut host_pack,
                                &blk.scale_shift_table_a2v_ca_video[4 * v_dim..],
                                &cav_a2v_gate_ada,
                                0,
                                v_dim,
                            ),
                            pack_mod_vec(
                                &mut host_pack,
                                &blk.scale_shift_table_a2v_ca_video,
                                &cav_v_ss_ada,
                                2,
                                v_dim,
                            ),
                            pack_mod_vec(
                                &mut host_pack,
                                &blk.scale_shift_table_a2v_ca_video,
                                &cav_v_ss_ada,
                                3,
                                v_dim,
                            ),
                        )
                    } else {
                        (0, 0, 0, 0, 0)
                    };
                    c_offs.push(VideoCondModOffsets {
                        v_shift_msa: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            0,
                            v_dim,
                        ),
                        v_scale_msa: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            1,
                            v_dim,
                        ),
                        v_gate_msa: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            2,
                            v_dim,
                        ),
                        v_shift_mlp: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            3,
                            v_dim,
                        ),
                        v_scale_mlp: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            4,
                            v_dim,
                        ),
                        v_gate_mlp: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            5,
                            v_dim,
                        ),
                        v_q_shift: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            6,
                            v_dim,
                        ),
                        v_q_scale: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            7,
                            v_dim,
                        ),
                        v_ca_gate: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            8,
                            v_dim,
                        ),
                        v_a2v_sc,
                        v_a2v_sh,
                        a2v_gate,
                        v_v2a_sc,
                        v_v2a_sh,
                    });
                }
                let cv_cat = [cv_t_emb.as_slice(), cv_t_emb.as_slice()].concat();
                let cv_out_shift = pack_mod_vec(
                    &mut host_pack,
                    &self.out_scale_shift_table,
                    &cv_cat,
                    0,
                    v_dim,
                );
                let cv_out_scale = pack_mod_vec(
                    &mut host_pack,
                    &self.out_scale_shift_table,
                    &cv_cat,
                    1,
                    v_dim,
                );
                (Some(c_offs), cv_out_shift, cv_out_scale)
            } else {
                (None, v_out_shift_off, v_out_scale_off)
            };

        // Build contiguous `(tok_start, tok_count, is_cond)` video token segments (1 for T2V,
        // 2-3 for I2V first/last frame conditioning).
        let frame_toks = video_shape.height * video_shape.width;
        let mut v_segments: Vec<(usize, usize, bool)> = Vec::with_capacity(3);
        if let Some(fc) = active_cond {
            if video_shape.frames <= 1 {
                v_segments.push((0, v_tokens, true));
            } else {
                let mid_start = if fc.first_frame {
                    v_segments.push((0, frame_toks, true));
                    frame_toks
                } else {
                    0
                };
                let mid_end = if fc.last_frame {
                    v_tokens - frame_toks
                } else {
                    v_tokens
                };
                if mid_end > mid_start {
                    v_segments.push((mid_start, mid_end - mid_start, false));
                }
                if fc.last_frame {
                    v_segments.push((v_tokens - frame_toks, frame_toks, true));
                }
            }
        } else {
            v_segments.push((0, v_tokens, false));
        }

        ws.mod_pack.write_slice(0, &host_pack)?;

        Ok(PackedModulations {
            blk_offsets,
            cond_blk_offsets,
            v_out_shift_off,
            v_out_scale_off,
            cond_v_out_shift_off,
            cond_v_out_scale_off,
            a_out_shift_off,
            a_out_scale_off,
            v_segments,
        })
    }
}
