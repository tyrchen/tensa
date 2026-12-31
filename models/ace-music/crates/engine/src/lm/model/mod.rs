//! Looped Qwen3.5-2B language model on native Apple Metal 3/4 (`clade:DES-438`, `clade:RES-186`).
//!
//! Expands 24 physical layers (`18 GDN + 6 Full Attention`) into `16 + 8 * loop_depth` logical
//! visits with orthogonal boundary injection (`orthoinj`), strict-FP32 GDN recurrent state per
//! logical visit, and 32,770-row sliced LM head in the `music` stage.

mod config;
mod decode_graph;
mod embed;
mod forward;
mod loader;
mod speculative;
mod state;

#[cfg(test)]
mod tests;

use std::sync::Arc;

pub(crate) use self::embed::EmbedTable;
pub use self::{
    config::{
        FullAttnLayerWeights, GdnLayerWeights, LoopBoundaryWeights, LoopedQwen35Config,
        PhysicalLayerWeights,
    },
    state::{LmState, SpecVerifyCapture, StageBlockLogits},
};
use crate::{
    lm::error::{LmError, LmResult},
    metal_runtime::{MetalBuffer, MetalContext, MetalResidencySet},
};

/// Complete Looped Qwen3.5 language model resident on native Apple Metal.
#[derive(Debug)]
pub struct LoopedQwen35Model {
    ctx: Arc<MetalContext>,
    cfg: LoopedQwen35Config,
    embed_tokens: EmbedTable,
    layers: Vec<PhysicalLayerWeights>,
    loop_boundary: LoopBoundaryWeights,
    final_norm: MetalBuffer,
    _residency: MetalResidencySet,
}

impl LoopedQwen35Model {
    /// Assembles a resident [`LoopedQwen35Model`] from loaded GPU buffers and pins them into a
    /// [`MetalResidencySet`].
    ///
    /// # Errors
    /// Returns [`LmError::Config`] if layer count mismatches config or residency creation fails.
    pub fn from_parts(
        ctx: Arc<MetalContext>,
        cfg: LoopedQwen35Config,
        embed_tokens: MetalBuffer,
        layers: Vec<PhysicalLayerWeights>,
        loop_boundary: LoopBoundaryWeights,
        final_norm: MetalBuffer,
    ) -> LmResult<Self> {
        Self::from_parts_embed(
            ctx,
            cfg,
            EmbedTable::Bf16(embed_tokens),
            layers,
            loop_boundary,
            final_norm,
        )
    }

    fn from_parts_embed(
        ctx: Arc<MetalContext>,
        cfg: LoopedQwen35Config,
        embed_tokens: EmbedTable,
        layers: Vec<PhysicalLayerWeights>,
        loop_boundary: LoopBoundaryWeights,
        final_norm: MetalBuffer,
    ) -> LmResult<Self> {
        if layers.len() != cfg.num_physical_layers {
            return Err(LmError::Config(format!(
                "expected {} physical layers, got {}",
                cfg.num_physical_layers,
                layers.len()
            )));
        }
        let mut residency = ctx.new_residency_set(512)?;
        embed_tokens.add_to_residency(&mut residency);
        residency.add_buffer(&final_norm);
        loop_boundary.projection.add_to_residency(&mut residency);
        residency.add_buffer(&loop_boundary.scale_f32);
        residency.add_buffer(&loop_boundary.decay_f32);
        residency.add_buffer(&loop_boundary.initial_state);
        for layer in &layers {
            match layer {
                PhysicalLayerWeights::Gdn(g) => {
                    residency.add_buffer(&g.input_layernorm);
                    g.in_proj_qkv.add_to_residency(&mut residency);
                    g.in_proj_z.add_to_residency(&mut residency);
                    g.in_proj_b.add_to_residency(&mut residency);
                    g.in_proj_a.add_to_residency(&mut residency);
                    residency.add_buffer(&g.conv1d_weight);
                    residency.add_buffer(&g.a_log_f32);
                    residency.add_buffer(&g.dt_bias_f32);
                    residency.add_buffer(&g.norm_weight);
                    g.out_proj.add_to_residency(&mut residency);
                    residency.add_buffer(&g.post_layernorm);
                    g.mlp_gate_up.add_to_residency(&mut residency);
                    g.mlp_down.add_to_residency(&mut residency);
                }
                PhysicalLayerWeights::FullAttn(a) => {
                    residency.add_buffer(&a.input_layernorm);
                    a.q_proj.add_to_residency(&mut residency);
                    a.k_proj.add_to_residency(&mut residency);
                    a.v_proj.add_to_residency(&mut residency);
                    residency.add_buffer(&a.q_norm);
                    residency.add_buffer(&a.k_norm);
                    a.o_proj.add_to_residency(&mut residency);
                    residency.add_buffer(&a.post_layernorm);
                    a.mlp_gate_up.add_to_residency(&mut residency);
                    a.mlp_down.add_to_residency(&mut residency);
                }
            }
        }
        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            cfg,
            embed_tokens,
            layers,
            loop_boundary,
            final_norm,
            _residency: residency,
        })
    }

    /// Returns the active model configuration.
    #[must_use]
    pub const fn config(&self) -> &LoopedQwen35Config {
        &self.cfg
    }

    /// Exposes the shared tied embedding / LM-head table for zero-copy reuse by `DSparkDrafter`.
    pub(crate) const fn embed_table(&self) -> &EmbedTable {
        &self.embed_tokens
    }
}

enum ChunkLogits {
    Full(Vec<f32>),
    MusicSliced(Vec<f32>, f32, f32),
    Block(StageBlockLogits),
}
