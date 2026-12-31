use super::{minicpm::MetalMiniCpmModel, primitives::MetalLinear};
use crate::{
    core::{config::LmConfig, error::Result},
    metal_runtime::{
        BufferSlice, CommandBatch, MetalBuffer, MetalContext, MetalOps, MetalResidencySet,
        SafetensorsReader, ScratchArena,
    },
};

/// Pure Metal local audio patch encoder (`LocEnc`).
#[derive(Debug)]
pub struct MetalLocEnc {
    special_token: MetalBuffer,
    in_proj: MetalLinear,
    encoder: MetalMiniCpmModel,
    hidden_size: usize,
}

impl MetalLocEnc {
    /// Loads `feat_encoder` weights at `prefix`.
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &LmConfig,
        input_dim: usize,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let (special_token, _) = reader.load_bf16_buffer(
            &format!("{prefix}.special_token"),
            ctx,
            residency.as_deref_mut(),
        )?;
        let in_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.in_proj"),
            input_dim,
            config.hidden_size,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let encoder = MetalMiniCpmModel::load(
            reader,
            &format!("{prefix}.encoder"),
            config,
            None,
            ctx,
            residency,
        )?;
        Ok(Self {
            special_token,
            in_proj,
            encoder,
            hidden_size: config.hidden_size,
        })
    }

    /// Encodes `num_patches` patches `x[num_patches, patch_size, feat_dim]` -> `out[num_patches,
    /// hidden_size]` inside `batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        num_patches: usize,
        patch_size: usize,
        owned_rope_keepalive: &mut Vec<MetalBuffer>,
    ) -> Result<()> {
        let mark = arena.mark();
        let proj_bytes = num_patches * patch_size * self.hidden_size * 2;
        let seq_len = patch_size + 1;
        let seq_bytes = num_patches * seq_len * self.hidden_size * 2;

        let proj_slice = arena.alloc_slice(proj_bytes)?;
        let seq_slice = arena.alloc_slice(seq_bytes)?;
        let enc_slice = arena.alloc_slice(seq_bytes)?;

        self.in_proj
            .forward(ops, batch, arena, x, proj_slice, num_patches * patch_size)?;
        ops.prepend_cls_token_bf16(
            batch,
            &self.special_token,
            proj_slice,
            seq_slice,
            num_patches,
            patch_size,
            self.hidden_size,
        )?;
        self.encoder.forward_bidirectional(
            ops,
            batch,
            arena,
            seq_slice,
            enc_slice,
            num_patches,
            seq_len,
            owned_rope_keepalive,
        )?;
        ops.gather_seq_pos_bf16(
            batch,
            enc_slice,
            out,
            num_patches,
            seq_len,
            self.hidden_size,
            0,
        )?;
        arena.restore(mark);
        Ok(())
    }
}

/// Pure Metal Finite Scalar Quantization (`FSQ`) bottleneck layer.
#[derive(Debug)]
pub struct MetalFsq {
    in_proj: MetalLinear,
    out_proj: MetalLinear,
    latent_dim: usize,
    scale: f32,
}

impl MetalFsq {
    /// Loads `fsq_layer.{in_proj, out_proj}`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        latent_dim: usize,
        scale: usize,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let in_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.in_proj"),
            in_dim,
            latent_dim,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let out_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.out_proj"),
            latent_dim,
            out_dim,
            true,
            None,
            None,
            ctx,
            residency,
        )?;
        Ok(Self {
            in_proj,
            out_proj,
            latent_dim,
            scale: scale as f32,
        })
    }

    /// Encodes `out = out_proj(round(tanh(in_proj(x)) * scale) / scale)` for `[rows, dim]`.
    pub fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let h_bytes = rows * self.latent_dim * 2;
        let h_slice = arena.alloc_slice(h_bytes)?;
        self.in_proj.forward(ops, batch, arena, x, h_slice, rows)?;
        ops.fsq_tanh_round_bf16(batch, h_slice, h_slice, self.scale, rows * self.latent_dim)?;
        self.out_proj
            .forward(ops, batch, arena, h_slice, out, rows)?;
        arena.restore(mark);
        Ok(())
    }
}
