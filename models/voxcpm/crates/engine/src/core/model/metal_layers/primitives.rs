use crate::{
    core::error::{Result, VoxCpmError},
    metal_runtime::{
        BufferSlice, CommandBatch, EmbeddingWeight, LinearWeight, LoraWeights, MetalBuffer,
        MetalContext, MetalOps, MetalResidencySet, SafetensorsReader, ScratchArena,
    },
};

/// Linear layer executing dense BF16 or MLX affine 4/8-bit quantized matmul + optional LoRA.
#[derive(Debug)]
pub struct MetalLinear {
    weight: LinearWeight,
    pub(super) lora: Option<LoraWeights>,
}

impl MetalLinear {
    /// Loads a dense or MLX affine-quantized linear layer at `prefix`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        in_features: usize,
        out_features: usize,
        expect_bias: bool,
        default_group_size: Option<usize>,
        default_bits: Option<usize>,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let weight = LinearWeight::load(
            reader,
            prefix,
            in_features,
            out_features,
            expect_bias,
            default_group_size,
            default_bits,
            ctx,
            residency,
        )?;
        Ok(Self { weight, lora: None })
    }

    /// Input feature dimension.
    #[must_use]
    pub const fn in_features(&self) -> usize {
        self.weight.in_features()
    }

    /// Output feature dimension.
    #[must_use]
    pub const fn out_features(&self) -> usize {
        self.weight.out_features()
    }

    /// Validates that a LoRA adapter's dimensions match this linear layer.
    pub fn validate_lora(&self, name: &str, adapter: &LoraWeights) -> Result<()> {
        if adapter.in_features != self.in_features() || adapter.out_features != self.out_features()
        {
            return Err(VoxCpmError::Weight {
                key: name.to_owned(),
                message: format!(
                    "LoRA adapter shape mismatch: adapter=({}->{}) != layer=({}->{})",
                    adapter.in_features,
                    adapter.out_features,
                    self.in_features(),
                    self.out_features()
                ),
            });
        }
        Ok(())
    }

    /// Attaches or replaces an optional runtime LoRA adapter after verifying dimensions.
    pub fn set_lora(&mut self, adapter: Option<LoraWeights>) -> Result<()> {
        if let Some(ref a) = adapter {
            self.validate_lora("linear", a)?;
        }
        self.lora = adapter;
        Ok(())
    }

    /// Encodes `y[m, N] = x[m, K] @ W^T (+ bias) (+ lora(x))` into `batch`.
    pub fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        m: usize,
    ) -> Result<()> {
        ops.linear(batch, x, &self.weight, y, m)?;
        if let Some(lora) = &self.lora {
            ops.add_lora(batch, arena, x, lora, y, m)?;
        }
        Ok(())
    }
}

/// Token embedding table supporting dense BF16 and MLX affine 4/8-bit quantization.
#[derive(Debug)]
pub struct MetalEmbedding {
    weight: EmbeddingWeight,
}

impl MetalEmbedding {
    /// Loads an embedding table at `prefix`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        vocab_size: usize,
        embed_dim: usize,
        default_group_size: Option<usize>,
        default_bits: Option<usize>,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let weight = EmbeddingWeight::load(
            reader,
            prefix,
            vocab_size,
            embed_dim,
            default_group_size,
            default_bits,
            ctx,
            residency,
        )?;
        Ok(Self { weight })
    }

    /// Encodes embedding lookup `out[seq_len, embed_dim] = table[ids] * scale`.
    pub fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        ids: BufferSlice<'_>,
        out: BufferSlice<'_>,
        seq_len: usize,
        scale: f32,
    ) -> Result<()> {
        ops.embed_lookup(batch, ids, &self.weight, out, seq_len, scale)?;
        Ok(())
    }
}

/// Native Metal BF16 RMSNorm layer.
#[derive(Debug)]
pub struct MetalRmsNorm {
    pub(super) weight: MetalBuffer,
    dim: usize,
    pub(super) eps: f32,
}

impl MetalRmsNorm {
    /// Loads `<prefix>.weight` as BF16.
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        eps: f32,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let key = format!("{prefix}.weight");
        let (weight, shape) = reader.load_bf16_buffer(&key, ctx, residency)?;
        let dim = *shape
            .last()
            .ok_or_else(|| VoxCpmError::weight(&key, "empty RMSNorm shape"))?;
        Ok(Self { weight, dim, eps })
    }

    /// Encodes per-row RMSNorm for `x[rows, dim] -> y[rows, dim]`.
    pub fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        ops.rmsnorm_bf16(batch, x, &self.weight, y, rows, self.dim, self.eps)?;
        Ok(())
    }
}
