//! Load-time GPU weight repacking into SM80+ Marlin tiles (`marlin_ops.cu`).

use tensa_core::{
    Backend, BackendError, DeviceBuffer, KernelEncoder, Placement, QuantWeight, Result,
};

use super::{MarlinKernels, MarlinRepackParams, MarlinWeight};

impl<B: Backend> MarlinKernels<B> {
    /// Repacks a standard 2-D affine quantized weight `[N, K]` (`bits in {4, 8}`, `K % 64 == 0`,
    /// `G in {64, 128}`) on GPU into [`MarlinWeight`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported specs or allocation failure.
    pub(crate) fn repack_linear(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        w: &QuantWeight<B>,
    ) -> Result<MarlinWeight<B>> {
        self.repack_3d(
            dev,
            batch,
            w.w_q.view(),
            w.scales.view(),
            w.biases.view(),
            1,
            w.out_dim,
            w.in_dim,
            w.bits,
            w.group_size,
        )
    }

    /// Repacks a 3-D affine quantized stack `[E, N, K]` (`bits in {4, 8}`, `K % 64 == 0`,
    /// `G in {64, 128}`) on GPU into [`MarlinWeight`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported specs or allocation failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn repack_3d(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        e: u32,
        n: u32,
        k: u32,
        bits: u32,
        g: u32,
    ) -> Result<MarlinWeight<B>> {
        if !matches!(bits, 4 | 6 | 8) || !matches!(g, 64 | 128) || k == 0 || !k.is_multiple_of(64) {
            return Err(BackendError::InvalidArgs {
                kernel: "marlin_repack",
                reason: format!("unsupported spec: E={e}, N={n}, K={k}, bits={bits}, G={g}"),
            });
        }
        let n_tiles = (n as usize).div_ceil(16);
        let k_tiles = (k as usize) / 64;
        let total_tiles = (e as usize)
            .checked_mul(n_tiles)
            .and_then(|v| v.checked_mul(k_tiles))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "marlin_repack",
                reason: "tile count overflow".to_owned(),
            })?;
        // 6-bit weights unpack losslessly into 8-bit Marlin tiles (exact same integer values and
        // scales/biases, zero quantization drift).
        let stored_bits = if bits == 4 { 4 } else { 8 };
        let w_tile_bytes: usize = if stored_bits == 4 { 512 } else { 1024 };
        let w_marlin = dev.alloc_buffer(total_tiles * w_tile_bytes, Placement::Device)?;
        let sb_marlin = dev.alloc_buffer(total_tiles * 64, Placement::Device)?;
        let params = MarlinRepackParams { n, k, g, e };
        let kernel = match bits {
            4 => &self.repack_4b,
            6 => &self.repack_6b_to_8b,
            _ => &self.repack_8b,
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, w_q)?;
        batch.set_buffer(1, scales)?;
        batch.set_buffer(2, biases)?;
        batch.set_buffer(3, w_marlin.view())?;
        batch.set_buffer(4, sb_marlin.view())?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((n_tiles, k_tiles, e as usize), (32, 1, 1))?;
        Ok(MarlinWeight {
            w_marlin,
            sb_marlin,
            out_dim: n,
            in_dim: k,
            bits: stored_bits,
            num_experts: e,
        })
    }

    /// Repacks paired `(gate[E, I, K], up[E, I, K])` affine quantized weights into one fused
    /// Marlin gate+up weight where each lane's `uint4` loads 8 gate rows and 8 up rows together.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported specs or allocation failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn repack_gate_up(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        e: u32,
        i: u32,
        k: u32,
        bits: u32,
        g: u32,
    ) -> Result<MarlinWeight<B>> {
        if !matches!(bits, 4 | 8)
            || !matches!(g, 64 | 128)
            || i == 0
            || !i.is_multiple_of(8)
            || k == 0
            || !k.is_multiple_of(64)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "marlin_repack_gate_up",
                reason: format!("unsupported spec: E={e}, I={i}, K={k}, bits={bits}, G={g}"),
            });
        }
        let pair_tiles = (i as usize) / 8;
        let k_tiles = (k as usize) / 64;
        let total_tiles = (e as usize)
            .checked_mul(pair_tiles)
            .and_then(|v| v.checked_mul(k_tiles))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "marlin_repack_gate_up",
                reason: "tile count overflow".to_owned(),
            })?;
        let w_tile_bytes: usize = if bits == 4 { 512 } else { 1024 };
        let w_marlin = dev.alloc_buffer(total_tiles * w_tile_bytes, Placement::Device)?;
        let sb_marlin = dev.alloc_buffer(total_tiles * 64, Placement::Device)?;
        let params = MarlinRepackParams { n: i, k, g, e };
        let kernel = if bits == 4 {
            &self.repack_gu_4b
        } else {
            &self.repack_gu_8b
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, gate_w)?;
        batch.set_buffer(1, gate_s)?;
        batch.set_buffer(2, gate_b)?;
        batch.set_buffer(3, up_w)?;
        batch.set_buffer(4, up_s)?;
        batch.set_buffer(5, up_b)?;
        batch.set_buffer(6, w_marlin.view())?;
        batch.set_buffer(7, sb_marlin.view())?;
        batch.set_bytes(8, &params)?;
        batch.dispatch_threadgroups((pair_tiles, k_tiles, e as usize), (32, 1, 1))?;
        Ok(MarlinWeight {
            w_marlin,
            sb_marlin,
            out_dim: i,
            in_dim: k,
            bits,
            num_experts: e,
        })
    }
}
