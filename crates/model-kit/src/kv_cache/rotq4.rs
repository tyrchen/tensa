//! GPU-direct 4-bit Walsh-Hadamard rotated KV (`KvDType::RotQ4`) append, fused attention,
//! Split-KV FlashDecoding, and dequantization helpers for [`UnifiedKvCache<B>`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    KvHadamardParams, KvRotDequant4bParams, KvRotQuant4bParams, NopeAttnParams, SharedKvRotOps,
    SharedNopeAttnOps, kv_rot_4b_group_size,
};

use super::{KvDType, KvLayerLayout, UnifiedKvCache};
use crate::error::{ModelKitError, Result};

impl<B: Backend> UnifiedKvCache<B> {
    /// Encodes GPU-direct Walsh-Hadamard 4-bit rotated KV append (`k_bf16`, `v_bf16`) into
    /// `layer`'s fixed-address packed nibbles and `f16` `(scale, min)` metadata buffers using
    /// [`SharedKvRotOps::rot_quant_4b_bf16`].
    ///
    /// Supports both `Full` and `SlidingWindow` ring wrapping automatically via `capacity`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if `dtype != KvDType::RotQ4` or propagates
    /// dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rotq4_append(
        &self,
        batch: &mut B::Batch,
        kv_rot: &SharedKvRotOps<B>,
        layer: usize,
        k_bf16: B::View<'_>,
        v_bf16: B::View<'_>,
        start_pos: u32,
        num_tokens: u32,
    ) -> Result<()> {
        let ldtype = self.layer_dtype(layer)?;
        if ldtype != KvDType::RotQ4 {
            return Err(ModelKitError::InvalidConfig(format!(
                "encode_rotq4_append requires KvDType::RotQ4 on layer {layer}, got {ldtype:?}"
            )));
        }
        let cap = self.layer_capacity(layer)?;
        let k_packed = self.layer_k(layer)?;
        let v_packed = self.layer_v(layer)?;
        let k_meta = self.layer_k_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing RotQ4 k_meta buffer".to_owned())
        })?;
        let v_meta = self.layer_v_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing RotQ4 v_meta buffer".to_owned())
        })?;
        let params = KvRotQuant4bParams {
            num_tokens,
            n_kv_heads: u32::try_from(self.config.num_kv_heads).map_err(|_| {
                ModelKitError::InvalidConfig("num_kv_heads exceeds u32::MAX".to_owned())
            })?,
            head_dim: u32::try_from(self.config.head_dim).map_err(|_| {
                ModelKitError::InvalidConfig("head_dim exceeds u32::MAX".to_owned())
            })?,
            group_size: u32::try_from(kv_rot_4b_group_size(self.config.head_dim)).map_err(
                |_| ModelKitError::InvalidConfig("group_size exceeds u32::MAX".to_owned()),
            )?,
            start_pos,
            capacity: u32::try_from(cap).map_err(|_| {
                ModelKitError::InvalidConfig("layer capacity exceeds u32::MAX".to_owned())
            })?,
            page_size: 0,
            num_pages: 0,
        };
        kv_rot.rot_quant_4b_bf16(batch, k_bf16, None, k_packed.view(), k_meta.view(), params)?;
        kv_rot.rot_quant_4b_bf16(batch, v_bf16, None, v_packed.view(), v_meta.view(), params)?;
        Ok(())
    }

    /// Encodes fused GPU-direct `RotQ4` KV append + Hadamard-rotated causal GQA attention + output
    /// inverse Hadamard rotation in a single zero-allocation command batch using
    /// [`SharedKvRotOps`] and [`SharedNopeAttnOps::gqa_attn_rotq4_bf16`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if `dtype != KvDType::RotQ4` or `layer` is not
    /// `KvLayerLayout::Full`, or propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rotq4_append_and_attend(
        &self,
        batch: &mut B::Batch,
        kv_rot: &SharedKvRotOps<B>,
        attn: &SharedNopeAttnOps<B>,
        layer: usize,
        q_bf16: B::View<'_>,
        k_bf16: B::View<'_>,
        v_bf16: B::View<'_>,
        q_rot_scratch: B::View<'_>,
        out_rot_scratch: B::View<'_>,
        out_bf16: B::View<'_>,
        start_pos: u32,
        num_tokens: u32,
        n_heads: u32,
        scale: f32,
    ) -> Result<()> {
        let ldtype = self.layer_dtype(layer)?;
        if ldtype != KvDType::RotQ4 {
            return Err(ModelKitError::InvalidConfig(format!(
                "encode_rotq4_append_and_attend requires KvDType::RotQ4 on layer {layer}, got \
                 {ldtype:?}"
            )));
        }
        let layout = self.config.layer_layouts.get(layer).ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "layer index {layer} out of bounds (layers={})",
                self.config.layer_layouts.len()
            ))
        })?;
        if !matches!(layout, KvLayerLayout::Full) {
            return Err(ModelKitError::InvalidConfig(
                "encode_rotq4_append_and_attend requires KvLayerLayout::Full".to_owned(),
            ));
        }
        let kv_len = start_pos.checked_add(num_tokens).ok_or_else(|| {
            ModelKitError::InvalidInput("start_pos + num_tokens overflow".to_owned())
        })?;
        if (kv_len as usize) > self.layer_capacity(layer)? {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: kv_len as usize,
                capacity: self.layer_capacity(layer)?,
            });
        }
        let hd = u32::try_from(self.config.head_dim)
            .map_err(|_| ModelKitError::InvalidConfig("head_dim exceeds u32::MAX".to_owned()))?;
        let n_kv_heads = u32::try_from(self.config.num_kv_heads).map_err(|_| {
            ModelKitError::InvalidConfig("num_kv_heads exceeds u32::MAX".to_owned())
        })?;
        let q_rows = num_tokens
            .checked_mul(n_heads)
            .ok_or_else(|| ModelKitError::InvalidInput("q_rows overflow".to_owned()))?;

        // 1. Append rotated 4-bit K/V and rotate Q in parallel.
        self.encode_rotq4_append(batch, kv_rot, layer, k_bf16, v_bf16, start_pos, num_tokens)?;
        kv_rot.hadamard_rot_bf16(
            batch,
            q_bf16,
            B::reborrow(q_rot_scratch),
            KvHadamardParams {
                num_rows: q_rows,
                head_dim: hd,
                pad0: 0,
                pad1: 0,
            },
        )?;
        batch.barrier()?;

        // 2. Causal GQA attention directly in rotated 4-bit space.
        let k_packed = self.layer_k(layer)?;
        let v_packed = self.layer_v(layer)?;
        let k_meta = self.layer_k_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing RotQ4 k_meta buffer".to_owned())
        })?;
        let v_meta = self.layer_v_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing RotQ4 v_meta buffer".to_owned())
        })?;
        attn.gqa_attn_rotq4_bf16(
            batch,
            q_rot_scratch,
            k_packed.view(),
            k_meta.view(),
            v_packed.view(),
            v_meta.view(),
            B::reborrow(out_rot_scratch),
            NopeAttnParams {
                q_len: num_tokens,
                kv_len,
                start_pos,
                n_heads,
                n_kv_heads,
                head_dim: hd,
                num_splits: 1,
                group_size: u32::try_from(kv_rot_4b_group_size(self.config.head_dim)).map_err(
                    |_| ModelKitError::InvalidConfig("group_size exceeds u32::MAX".to_owned()),
                )?,
                scale,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        )?;
        batch.barrier()?;

        // 3. Single self-inverse Hadamard rotation on output O.
        kv_rot.hadamard_rot_bf16(
            batch,
            out_rot_scratch,
            out_bf16,
            KvHadamardParams {
                num_rows: q_rows,
                head_dim: hd,
                pad0: 0,
                pad1: 0,
            },
        )?;
        Ok(())
    }

    /// Encodes Split-KV FlashDecoding (`q_len == 1`) directly over `layer`'s 4-bit Hadamard
    /// rotated KV buffers using [`SharedKvRotOps::hadamard_rot_bf16`] and
    /// [`SharedNopeAttnOps::gqa_decode_splitkv_rotq4_bf16`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if `dtype != KvDType::RotQ4` or `layer` is not
    /// `KvLayerLayout::Full`, or propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rotq4_decode_splitkv(
        &self,
        batch: &mut B::Batch,
        kv_rot: &SharedKvRotOps<B>,
        attn: &SharedNopeAttnOps<B>,
        layer: usize,
        q_bf16: B::View<'_>,
        q_rot_scratch: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        out_rot_scratch: B::View<'_>,
        out_bf16: B::View<'_>,
        kv_len: u32,
        n_heads: u32,
        num_splits: u32,
        scale: f32,
    ) -> Result<()> {
        let ldtype = self.layer_dtype(layer)?;
        if ldtype != KvDType::RotQ4 {
            return Err(ModelKitError::InvalidConfig(format!(
                "encode_rotq4_decode_splitkv requires KvDType::RotQ4 on layer {layer}, got \
                 {ldtype:?}"
            )));
        }
        let layout = self.config.layer_layouts.get(layer).ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "layer index {layer} out of bounds (layers={})",
                self.config.layer_layouts.len()
            ))
        })?;
        if !matches!(layout, KvLayerLayout::Full) {
            return Err(ModelKitError::InvalidConfig(
                "encode_rotq4_decode_splitkv requires KvLayerLayout::Full".to_owned(),
            ));
        }
        let hd = u32::try_from(self.config.head_dim)
            .map_err(|_| ModelKitError::InvalidConfig("head_dim exceeds u32::MAX".to_owned()))?;
        let n_kv_heads = u32::try_from(self.config.num_kv_heads).map_err(|_| {
            ModelKitError::InvalidConfig("num_kv_heads exceeds u32::MAX".to_owned())
        })?;
        kv_rot.hadamard_rot_bf16(
            batch,
            q_bf16,
            B::reborrow(q_rot_scratch),
            KvHadamardParams {
                num_rows: n_heads,
                head_dim: hd,
                pad0: 0,
                pad1: 0,
            },
        )?;
        batch.barrier()?;
        let k_packed = self.layer_k(layer)?;
        let v_packed = self.layer_v(layer)?;
        let k_meta = self.layer_k_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing RotQ4 k_meta buffer".to_owned())
        })?;
        let v_meta = self.layer_v_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing RotQ4 v_meta buffer".to_owned())
        })?;
        attn.gqa_decode_splitkv_rotq4_bf16(
            batch,
            q_rot_scratch,
            k_packed.view(),
            k_meta.view(),
            v_packed.view(),
            v_meta.view(),
            partial_o_f32,
            partial_lse_f32,
            B::reborrow(out_rot_scratch),
            NopeAttnParams {
                q_len: 1,
                kv_len,
                start_pos: kv_len.saturating_sub(1),
                n_heads,
                n_kv_heads,
                head_dim: hd,
                num_splits,
                group_size: u32::try_from(kv_rot_4b_group_size(self.config.head_dim)).map_err(
                    |_| ModelKitError::InvalidConfig("group_size exceeds u32::MAX".to_owned()),
                )?,
                scale,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        )?;
        batch.barrier()?;
        kv_rot.hadamard_rot_bf16(
            batch,
            out_rot_scratch,
            out_bf16,
            KvHadamardParams {
                num_rows: n_heads,
                head_dim: hd,
                pad0: 0,
                pad1: 0,
            },
        )?;
        Ok(())
    }

    /// Encodes GPU-direct dequantization of `num_rows` physical `(slot, head)` pairs from a
    /// `RotQ4` layer back into BF16 via [`SharedKvRotOps::rot_dequant_4b_bf16`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if `dtype != KvDType::RotQ4` or propagates
    /// dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rotq4_dequant_rows(
        &self,
        batch: &mut B::Batch,
        kv_rot: &SharedKvRotOps<B>,
        layer: usize,
        num_rows: u32,
        k_out_bf16: B::View<'_>,
        v_out_bf16: B::View<'_>,
        unrotate: bool,
    ) -> Result<()> {
        let ldtype = self.layer_dtype(layer)?;
        if ldtype != KvDType::RotQ4 {
            return Err(ModelKitError::InvalidConfig(format!(
                "encode_rotq4_dequant_rows requires KvDType::RotQ4 on layer {layer}, got \
                 {ldtype:?}"
            )));
        }
        let k_packed = self.layer_k(layer)?;
        let v_packed = self.layer_v(layer)?;
        let k_meta = self.layer_k_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing RotQ4 k_meta buffer".to_owned())
        })?;
        let v_meta = self.layer_v_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing RotQ4 v_meta buffer".to_owned())
        })?;
        let params = KvRotDequant4bParams {
            num_rows,
            head_dim: u32::try_from(self.config.head_dim).map_err(|_| {
                ModelKitError::InvalidConfig("head_dim exceeds u32::MAX".to_owned())
            })?,
            group_size: u32::try_from(kv_rot_4b_group_size(self.config.head_dim)).map_err(
                |_| ModelKitError::InvalidConfig("group_size exceeds u32::MAX".to_owned()),
            )?,
            unrotate: u32::from(unrotate),
        };
        kv_rot.rot_dequant_4b_bf16(batch, k_packed.view(), k_meta.view(), k_out_bf16, params)?;
        kv_rot.rot_dequant_4b_bf16(batch, v_packed.view(), v_meta.view(), v_out_bf16, params)?;
        Ok(())
    }
}
