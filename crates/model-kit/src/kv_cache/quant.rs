//! Quantized KV cache encode, append, attention, and host reference helpers (`Fp8E4m3`, `Int8`,
//! and 4-bit Walsh-Hadamard `RotQ4`) for [`UnifiedKvCache<B>`].
//!
//! All GPU paths operate directly on pre-allocated fixed-address K/V and scale buffers so decode
//! steps remain zero-allocation and 100% compatible with [`tensa_ops::DecodeStepGraph`] CUDA
//! Graph capture and replay.
#![forbid(unsafe_code)]

use half::{bf16, f16};
use tensa_core::{Backend, DeviceBuffer, F8E4M3_MAX, f8e4m3_to_f32, f32_to_f8e4m3};
use tensa_ops::{
    Fp8Format, PagedGqaDecodeParams, PagedKvScatterParams, SharedFp8TrainOps, SharedPagedInferOps,
    fwht_f32_inplace, is_valid_kv_rot_head_dim, kv_rot_4b_group_size,
};

use super::{KvDType, UnifiedKvCache};
use crate::error::{ModelKitError, Result};

const SCALE_FLOOR: f32 = 1e-12;

/// Quantizes one BF16 KV row `[num_kv_heads, head_dim]` into OCP `F8E4M3` bytes and per-head
/// FP32 absmax scales (`scale = max(amax / 448.0, 1e-12)`), matching
/// [`SharedPagedInferOps::paged_kv_scatter_fp8`].
#[must_use]
pub fn quantize_row_fp8_e4m3(
    src_bf16: &[bf16],
    num_kv_heads: usize,
    head_dim: usize,
) -> (Vec<u8>, Vec<f32>) {
    let total = num_kv_heads.saturating_mul(head_dim);
    let mut out = vec![0_u8; total];
    let mut scales = vec![SCALE_FLOOR; num_kv_heads];
    for h in 0..num_kv_heads {
        let base = h * head_dim;
        let Some(src_head) = src_bf16.get(base..base + head_dim) else {
            break;
        };
        let mut amax = 0.0_f32;
        for &v in src_head {
            amax = amax.max(v.to_f32().abs());
        }
        let sc = (amax / F8E4M3_MAX).max(SCALE_FLOOR);
        let inv = 1.0_f32 / sc;
        if let Some(s_slot) = scales.get_mut(h) {
            *s_slot = sc;
        }
        if let Some(dst_head) = out.get_mut(base..base + head_dim) {
            for (d, &v) in src_head.iter().enumerate() {
                if let Some(dst) = dst_head.get_mut(d) {
                    *dst = f32_to_f8e4m3(v.to_f32() * inv);
                }
            }
        }
    }
    (out, scales)
}

/// Dequantizes one `F8E4M3` KV row `[num_kv_heads, head_dim]` and its per-head FP32 scales back
/// into FP32.
#[must_use]
pub fn dequantize_row_fp8_e4m3(
    packed: &[u8],
    scales: &[f32],
    num_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let total = num_kv_heads.saturating_mul(head_dim);
    let mut out = vec![0.0_f32; total];
    for h in 0..num_kv_heads {
        let sc = scales.get(h).copied().unwrap_or(1.0);
        let base = h * head_dim;
        if let (Some(src), Some(dst)) = (
            packed.get(base..base + head_dim),
            out.get_mut(base..base + head_dim),
        ) {
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                *d = f8e4m3_to_f32(*s) * sc;
            }
        }
    }
    out
}

/// Quantizes one BF16 KV row `[num_kv_heads, head_dim]` into symmetric signed `i8` (`-127..=127`,
/// stored as raw `u8` bytes) plus per-head FP32 absmax scales (`scale = max(amax / 127.0, 1e-12)`).
#[must_use]
pub fn quantize_row_int8(
    src_bf16: &[bf16],
    num_kv_heads: usize,
    head_dim: usize,
) -> (Vec<u8>, Vec<f32>) {
    let total = num_kv_heads.saturating_mul(head_dim);
    let mut out = vec![0_u8; total];
    let mut scales = vec![SCALE_FLOOR; num_kv_heads];
    for h in 0..num_kv_heads {
        let base = h * head_dim;
        let Some(src_head) = src_bf16.get(base..base + head_dim) else {
            break;
        };
        let mut amax = 0.0_f32;
        for &v in src_head {
            amax = amax.max(v.to_f32().abs());
        }
        let sc = (amax / 127.0_f32).max(SCALE_FLOOR);
        let inv = 1.0_f32 / sc;
        if let Some(s_slot) = scales.get_mut(h) {
            *s_slot = sc;
        }
        if let Some(dst_head) = out.get_mut(base..base + head_dim) {
            for (d, &v) in src_head.iter().enumerate() {
                if let Some(dst) = dst_head.get_mut(d) {
                    #[allow(clippy::cast_possible_truncation)]
                    let q = (v.to_f32() * inv).round().clamp(-127.0, 127.0) as i8;
                    *dst = q.to_le_bytes()[0];
                }
            }
        }
    }
    (out, scales)
}

/// Dequantizes one symmetric `Int8` KV row `[num_kv_heads, head_dim]` and its per-head FP32
/// scales back into FP32.
#[must_use]
pub fn dequantize_row_int8(
    packed: &[u8],
    scales: &[f32],
    num_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let total = num_kv_heads.saturating_mul(head_dim);
    let mut out = vec![0.0_f32; total];
    for h in 0..num_kv_heads {
        let sc = scales.get(h).copied().unwrap_or(1.0);
        let base = h * head_dim;
        if let (Some(src), Some(dst)) = (
            packed.get(base..base + head_dim),
            out.get_mut(base..base + head_dim),
        ) {
            for (&s, d) in src.iter().zip(dst.iter_mut()) {
                *d = f32::from(i8::from_le_bytes([s])) * sc;
            }
        }
    }
    out
}

/// Quantizes one BF16 KV row `[num_kv_heads, head_dim]` using the normalized Walsh-Hadamard
/// transform + asymmetric 4-bit group quantization (`group_size = min(32, head_dim)`), matching
/// [`SharedKvRotOps::rot_quant_4b_bf16`] bit-for-bit.
///
/// Returns `(packed_u8, meta_f16_bits)` where `packed_u8` has length `num_kv_heads * (head_dim /
/// 2)` and `meta_f16_bits` stores `num_kv_heads * (head_dim / group_size) * 2` raw `f16` bit
/// patterns (`[scale, min]` per group).
#[must_use]
pub fn quantize_row_rotq4(
    src_bf16: &[bf16],
    num_kv_heads: usize,
    head_dim: usize,
) -> (Vec<u8>, Vec<u16>) {
    if !is_valid_kv_rot_head_dim(head_dim) || num_kv_heads == 0 {
        return (Vec::new(), Vec::new());
    }
    let gs = kv_rot_4b_group_size(head_dim);
    let num_groups = head_dim / gs;
    let half_d = head_dim / 2;
    let mut packed = vec![0_u8; num_kv_heads * half_d];
    let mut meta = vec![0_u16; num_kv_heads * num_groups * 2];
    let mut rot = vec![0.0_f32; head_dim];

    for h in 0..num_kv_heads {
        let base = h * head_dim;
        let Some(src_head) = src_bf16.get(base..base + head_dim) else {
            break;
        };
        for (dst, &v) in rot.iter_mut().zip(src_head.iter()) {
            *dst = v.to_f32();
        }
        fwht_f32_inplace(&mut rot);

        let p_base = h * half_d;
        let m_base = h * num_groups * 2;
        for g in 0..num_groups {
            let g_off = g * gs;
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &v in &rot[g_off..g_off + gs] {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let h_scale = f16::from_f32((max_v - min_v) * (1.0_f32 / 15.0_f32));
            let h_min = f16::from_f32(min_v);
            let q_scale = h_scale.to_f32();
            let q_min = h_min.to_f32();
            let inv_scale = if q_scale > SCALE_FLOOR {
                1.0_f32 / q_scale
            } else {
                0.0_f32
            };
            if let Some(ms) = meta.get_mut(m_base + g * 2) {
                *ms = h_scale.to_bits();
            }
            if let Some(mm) = meta.get_mut(m_base + g * 2 + 1) {
                *mm = h_min.to_bits();
            }
            for p_i in 0..(gs / 2) {
                let v0 = rot[g_off + p_i * 2];
                let v1 = rot[g_off + p_i * 2 + 1];
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let q0 = ((v0 - q_min) * inv_scale).round().clamp(0.0, 15.0) as u8;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let q1 = ((v1 - q_min) * inv_scale).round().clamp(0.0, 15.0) as u8;
                if let Some(dst) = packed.get_mut(p_base + g_off / 2 + p_i) {
                    *dst = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
        }
    }
    (packed, meta)
}

/// Dequantizes one `RotQ4` KV row `[num_kv_heads, head_dim]` back into FP32 (applying self-inverse
/// FWHT when `unrotate` is `true`).
#[must_use]
pub fn dequantize_row_rotq4(
    packed: &[u8],
    meta_f16_bits: &[u16],
    num_kv_heads: usize,
    head_dim: usize,
    unrotate: bool,
) -> Vec<f32> {
    if !is_valid_kv_rot_head_dim(head_dim) || num_kv_heads == 0 {
        return Vec::new();
    }
    let gs = kv_rot_4b_group_size(head_dim);
    let num_groups = head_dim / gs;
    let half_d = head_dim / 2;
    let mut out = vec![0.0_f32; num_kv_heads * head_dim];

    for h in 0..num_kv_heads {
        let p_base = h * half_d;
        let m_base = h * num_groups * 2;
        let o_base = h * head_dim;
        let Some(dst_head) = out.get_mut(o_base..o_base + head_dim) else {
            break;
        };
        for (d, dst) in dst_head.iter_mut().enumerate() {
            let g = d / gs;
            let sc = meta_f16_bits
                .get(m_base + g * 2)
                .map_or(0.0, |&bits| f16::from_bits(bits).to_f32());
            let mn = meta_f16_bits
                .get(m_base + g * 2 + 1)
                .map_or(0.0, |&bits| f16::from_bits(bits).to_f32());
            let byte = packed.get(p_base + d / 2).copied().unwrap_or(0);
            let q = if (d & 1) == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            *dst = f32::from(q).mul_add(sc, mn);
        }
        if unrotate {
            fwht_f32_inplace(dst_head);
        }
    }
    out
}

impl<B: Backend> UnifiedKvCache<B> {
    /// Writes raw companion scale/metadata bytes for `(layer, logical_pos)` on quantized caches.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on unquantized caches or
    /// [`ModelKitError::InvalidInput`] on size/layer mismatch.
    pub fn write_scale_row_bytes(
        &mut self,
        dev: &B,
        layer: usize,
        logical_pos: usize,
        k_scale_bytes: &[u8],
        v_scale_bytes: &[u8],
    ) -> Result<()> {
        let ldtype = self.layer_dtype(layer)?;
        if !ldtype.is_quantized() {
            return Err(ModelKitError::InvalidConfig(format!(
                "KV cache layer {layer} dtype {ldtype:?} has no companion scale buffers"
            )));
        }
        let scale_row_bytes = self.layer_scale_row_bytes(layer)?;
        if k_scale_bytes.len() != scale_row_bytes || v_scale_bytes.len() != scale_row_bytes {
            return Err(ModelKitError::InvalidInput(format!(
                "KV scale row bytes mismatch: expected {scale_row_bytes}, got k={} v={}",
                k_scale_bytes.len(),
                v_scale_bytes.len()
            )));
        }
        let slot = self.slot_for_pos(layer, logical_pos)?;
        let offset = slot.checked_mul(scale_row_bytes).ok_or_else(|| {
            ModelKitError::InvalidInput("KV scale row byte offset overflow".to_owned())
        })?;
        let (Some(ks), Some(vs)) = (self.k_scales[layer].as_mut(), self.v_scales[layer].as_mut())
        else {
            return Err(ModelKitError::InvalidConfig(
                "missing companion KV scale buffers".to_owned(),
            ));
        };
        dev.write_device_bytes_at(ks, offset, k_scale_bytes)?;
        dev.write_device_bytes_at(vs, offset, v_scale_bytes)?;
        self.bump_revision();
        Ok(())
    }

    /// Reads raw companion scale/metadata bytes for `(layer, logical_pos)` on quantized caches.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on unquantized caches or
    /// [`ModelKitError::InvalidInput`] on size/layer mismatch.
    pub fn read_scale_row_bytes(
        &self,
        dev: &B,
        layer: usize,
        logical_pos: usize,
        k_scale_out: &mut [u8],
        v_scale_out: &mut [u8],
    ) -> Result<()> {
        let ldtype = self.layer_dtype(layer)?;
        if !ldtype.is_quantized() {
            return Err(ModelKitError::InvalidConfig(format!(
                "KV cache layer {layer} dtype {ldtype:?} has no companion scale buffers"
            )));
        }
        let scale_row_bytes = self.layer_scale_row_bytes(layer)?;
        if k_scale_out.len() != scale_row_bytes || v_scale_out.len() != scale_row_bytes {
            return Err(ModelKitError::InvalidInput(format!(
                "KV scale row output mismatch: expected {scale_row_bytes}, got k={} v={}",
                k_scale_out.len(),
                v_scale_out.len()
            )));
        }
        let slot = self.slot_for_pos(layer, logical_pos)?;
        let offset = slot.checked_mul(scale_row_bytes).ok_or_else(|| {
            ModelKitError::InvalidInput("KV scale row byte offset overflow".to_owned())
        })?;
        let (Some(ks), Some(vs)) = (self.k_scales[layer].as_ref(), self.v_scales[layer].as_ref())
        else {
            return Err(ModelKitError::InvalidConfig(
                "missing companion KV scale buffers".to_owned(),
            ));
        };
        dev.read_device_bytes_at(ks, offset, k_scale_out)?;
        dev.read_device_bytes_at(vs, offset, v_scale_out)?;
        Ok(())
    }

    /// Quantizes (or casts) one host BF16 K/V token row `[num_kv_heads * head_dim]` into the
    /// cache's configured [`KvDType`] and writes both payload and companion scales at `(layer,
    /// logical_pos)`.
    ///
    /// Works identically across CPU, Metal, and CUDA for every [`KvDType`] variant (`Bf16`, `F16`,
    /// `F32`, `Fp8E4m3`, `Int8`, `RotQ4`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on row length mismatch or propagates backend
    /// transfer errors.
    pub fn write_quantized_row_bf16(
        &mut self,
        dev: &B,
        layer: usize,
        logical_pos: usize,
        k_bf16: &[bf16],
        v_bf16: &[bf16],
    ) -> Result<()> {
        let row_elems = self.config.row_elements();
        if k_bf16.len() != row_elems || v_bf16.len() != row_elems {
            return Err(ModelKitError::InvalidInput(format!(
                "KV BF16 row mismatch: expected {row_elems} elems, got k={} v={}",
                k_bf16.len(),
                v_bf16.len()
            )));
        }
        let nkv = self.config.num_kv_heads;
        let hd = self.config.head_dim;
        let ldtype = self.layer_dtype(layer)?;
        match ldtype {
            KvDType::Bf16 => {
                let kb: Vec<u8> = k_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
                let vb: Vec<u8> = v_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.write_row_bytes(dev, layer, logical_pos, &kb, &vb)
            }
            KvDType::F16 => {
                let kb: Vec<u8> = k_bf16
                    .iter()
                    .flat_map(|v| f16::from_f32(v.to_f32()).to_le_bytes())
                    .collect();
                let vb: Vec<u8> = v_bf16
                    .iter()
                    .flat_map(|v| f16::from_f32(v.to_f32()).to_le_bytes())
                    .collect();
                self.write_row_bytes(dev, layer, logical_pos, &kb, &vb)
            }
            KvDType::F32 => {
                let kb: Vec<u8> = k_bf16
                    .iter()
                    .flat_map(|v| v.to_f32().to_le_bytes())
                    .collect();
                let vb: Vec<u8> = v_bf16
                    .iter()
                    .flat_map(|v| v.to_f32().to_le_bytes())
                    .collect();
                self.write_row_bytes(dev, layer, logical_pos, &kb, &vb)
            }
            KvDType::Fp8E4m3 => {
                let (kq, ks) = quantize_row_fp8_e4m3(k_bf16, nkv, hd);
                let (vq, vs) = quantize_row_fp8_e4m3(v_bf16, nkv, hd);
                let ksb: Vec<u8> = ks.iter().flat_map(|s| s.to_le_bytes()).collect();
                let vsb: Vec<u8> = vs.iter().flat_map(|s| s.to_le_bytes()).collect();
                self.write_row_bytes(dev, layer, logical_pos, &kq, &vq)?;
                self.write_scale_row_bytes(dev, layer, logical_pos, &ksb, &vsb)
            }
            KvDType::Int8 => {
                let (kq, ks) = quantize_row_int8(k_bf16, nkv, hd);
                let (vq, vs) = quantize_row_int8(v_bf16, nkv, hd);
                let ksb: Vec<u8> = ks.iter().flat_map(|s| s.to_le_bytes()).collect();
                let vsb: Vec<u8> = vs.iter().flat_map(|s| s.to_le_bytes()).collect();
                self.write_row_bytes(dev, layer, logical_pos, &kq, &vq)?;
                self.write_scale_row_bytes(dev, layer, logical_pos, &ksb, &vsb)
            }
            KvDType::RotQ4 => {
                let (kq, km) = quantize_row_rotq4(k_bf16, nkv, hd);
                let (vq, vm) = quantize_row_rotq4(v_bf16, nkv, hd);
                let kmb: Vec<u8> = km.iter().flat_map(|m| m.to_le_bytes()).collect();
                let vmb: Vec<u8> = vm.iter().flat_map(|m| m.to_le_bytes()).collect();
                self.write_row_bytes(dev, layer, logical_pos, &kq, &vq)?;
                self.write_scale_row_bytes(dev, layer, logical_pos, &kmb, &vmb)
            }
        }
    }

    /// Reads and dequantizes one KV token row at `(layer, logical_pos)` into `(k_f32, v_f32)` of
    /// length `num_kv_heads * head_dim` (unrotating `RotQ4` back to original coordinates).
    ///
    /// # Errors
    ///
    /// Propagates bounds or backend transfer errors.
    pub fn read_dequantized_row_f32(
        &self,
        dev: &B,
        layer: usize,
        logical_pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let ldtype = self.layer_dtype(layer)?;
        let row_bytes = self.layer_row_bytes(layer)?;
        let mut kb = vec![0_u8; row_bytes];
        let mut vb = vec![0_u8; row_bytes];
        self.read_row_bytes(dev, layer, logical_pos, &mut kb, &mut vb)?;
        let nkv = self.config.num_kv_heads;
        let hd = self.config.head_dim;

        match ldtype {
            KvDType::Bf16 => Ok((bytes_to_bf16_f32(&kb), bytes_to_bf16_f32(&vb))),
            KvDType::F16 => Ok((bytes_to_f16_f32(&kb), bytes_to_f16_f32(&vb))),
            KvDType::F32 => Ok((bytes_to_f32(&kb), bytes_to_f32(&vb))),
            KvDType::Fp8E4m3 => {
                let s_bytes = self.layer_scale_row_bytes(layer)?;
                let mut ksb = vec![0_u8; s_bytes];
                let mut vsb = vec![0_u8; s_bytes];
                self.read_scale_row_bytes(dev, layer, logical_pos, &mut ksb, &mut vsb)?;
                let ks = bytes_to_f32(&ksb);
                let vs = bytes_to_f32(&vsb);
                Ok((
                    dequantize_row_fp8_e4m3(&kb, &ks, nkv, hd),
                    dequantize_row_fp8_e4m3(&vb, &vs, nkv, hd),
                ))
            }
            KvDType::Int8 => {
                let s_bytes = self.layer_scale_row_bytes(layer)?;
                let mut ksb = vec![0_u8; s_bytes];
                let mut vsb = vec![0_u8; s_bytes];
                self.read_scale_row_bytes(dev, layer, logical_pos, &mut ksb, &mut vsb)?;
                let ks = bytes_to_f32(&ksb);
                let vs = bytes_to_f32(&vsb);
                Ok((
                    dequantize_row_int8(&kb, &ks, nkv, hd),
                    dequantize_row_int8(&vb, &vs, nkv, hd),
                ))
            }
            KvDType::RotQ4 => {
                let s_bytes = self.layer_scale_row_bytes(layer)?;
                let mut kmb = vec![0_u8; s_bytes];
                let mut vmb = vec![0_u8; s_bytes];
                self.read_scale_row_bytes(dev, layer, logical_pos, &mut kmb, &mut vmb)?;
                let km = bytes_to_u16(&kmb);
                let vm = bytes_to_u16(&vmb);
                Ok((
                    dequantize_row_rotq4(&kb, &km, nkv, hd, true),
                    dequantize_row_rotq4(&vb, &vm, nkv, hd, true),
                ))
            }
        }
    }

    /// Bulk-reads the first `num_slots` physical payload + companion scale rows for `layer` in at
    /// most 4 device-to-host transfers (eliminating $O(\text{seq\_len})$ per-row D2H syncs).
    ///
    /// # Errors
    ///
    /// Propagates bounds or backend transfer errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_layer_bulk_raw(
        &self,
        dev: &B,
        layer: usize,
        num_slots: usize,
        k_out: &mut Vec<u8>,
        v_out: &mut Vec<u8>,
        ks_out: &mut Vec<u8>,
        vs_out: &mut Vec<u8>,
    ) -> Result<()> {
        let cap = self.layer_capacity(layer)?;
        let slots = num_slots.min(cap);
        let row_bytes = self.layer_row_bytes(layer)?;
        let scale_row_bytes = self.layer_scale_row_bytes(layer)?;
        let payload_bytes = slots.saturating_mul(row_bytes);
        let scale_bytes = slots.saturating_mul(scale_row_bytes);
        k_out.resize(payload_bytes, 0);
        v_out.resize(payload_bytes, 0);
        ks_out.resize(scale_bytes, 0);
        vs_out.resize(scale_bytes, 0);
        if payload_bytes > 0 {
            dev.read_device_bytes_at(&self.k[layer], 0, k_out)?;
            dev.read_device_bytes_at(&self.v[layer], 0, v_out)?;
        }
        if scale_bytes > 0
            && let (Some(ks), Some(vs)) =
                (self.k_scales[layer].as_ref(), self.v_scales[layer].as_ref())
        {
            dev.read_device_bytes_at(ks, 0, ks_out)?;
            dev.read_device_bytes_at(vs, 0, vs_out)?;
        }
        Ok(())
    }

    /// Bulk-writes a contiguous slice of physical payload + companion scale rows starting at
    /// `start_slot` for `layer` in at most 4 host-to-device transfers.
    ///
    /// Does not bump `self.revision` because callers use it as the internal append backing an
    /// already-synchronized host mirror; external mutations (`clear`, `truncate`, `restore`,
    /// `write_row_bytes`, `write_quantized_row_bf16`) bump `revision`.
    ///
    /// # Errors
    ///
    /// Propagates bounds or backend transfer errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_layer_bulk_raw(
        &mut self,
        dev: &B,
        layer: usize,
        start_slot: usize,
        k_bytes: &[u8],
        v_bytes: &[u8],
        ks_bytes: &[u8],
        vs_bytes: &[u8],
    ) -> Result<()> {
        let row_bytes = self.layer_row_bytes(layer)?;
        let scale_row_bytes = self.layer_scale_row_bytes(layer)?;
        if !k_bytes.is_empty() {
            let p_off = start_slot.checked_mul(row_bytes).ok_or_else(|| {
                ModelKitError::InvalidInput("KV bulk write offset overflow".to_owned())
            })?;
            dev.write_device_bytes_at(&mut self.k[layer], p_off, k_bytes)?;
            dev.write_device_bytes_at(&mut self.v[layer], p_off, v_bytes)?;
        }
        if !ks_bytes.is_empty()
            && let (Some(ks), Some(vs)) =
                (self.k_scales[layer].as_mut(), self.v_scales[layer].as_mut())
        {
            let s_off = start_slot.checked_mul(scale_row_bytes).ok_or_else(|| {
                ModelKitError::InvalidInput("KV bulk scale offset overflow".to_owned())
            })?;
            dev.write_device_bytes_at(ks, s_off, ks_bytes)?;
            dev.write_device_bytes_at(vs, s_off, vs_bytes)?;
        }
        Ok(())
    }

    /// Encodes GPU-direct FP8 E4M3 quantization + scatter into `layer`'s pre-allocated
    /// fixed-address `k`/`v` and `k_scales`/`v_scales` buffers via
    /// [`SharedPagedInferOps::paged_kv_scatter_fp8`] (`block_size = 1`, zero host sync, CUDA Graph
    /// capture-safe).
    ///
    /// `slot_mapping` holds `num_tokens` physical slot indices (`u32`), where `u32::MAX` skips a
    /// padded token safely inside bucketed CUDA Graphs.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if `dtype != KvDType::Fp8E4m3` or propagates
    /// backend dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_append_quant_kv(
        &self,
        batch: &mut B::Batch,
        paged_ops: &SharedPagedInferOps<B>,
        layer: usize,
        k_bf16: B::View<'_>,
        v_bf16: B::View<'_>,
        slot_mapping: B::View<'_>,
        num_tokens: u32,
    ) -> Result<()> {
        let ldtype = self.layer_dtype(layer)?;
        if ldtype != KvDType::Fp8E4m3 {
            return Err(ModelKitError::InvalidConfig(format!(
                "encode_append_quant_kv (paged FP8) requires KvDType::Fp8E4m3 on layer {layer}, \
                 got {ldtype:?}"
            )));
        }
        let k_pool = self.layer_k(layer)?;
        let v_pool = self.layer_v(layer)?;
        let k_scales = self.layer_k_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing FP8 k_scales buffer".to_owned())
        })?;
        let v_scales = self.layer_v_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing FP8 v_scales buffer".to_owned())
        })?;
        let n_kv_heads = u32::try_from(self.config.num_kv_heads).map_err(|_| {
            ModelKitError::InvalidConfig("num_kv_heads exceeds u32::MAX".to_owned())
        })?;
        let head_dim = u32::try_from(self.config.head_dim)
            .map_err(|_| ModelKitError::InvalidConfig("head_dim exceeds u32::MAX".to_owned()))?;
        paged_ops.paged_kv_scatter_fp8(
            batch,
            k_bf16,
            v_bf16,
            slot_mapping,
            k_pool.view(),
            v_pool.view(),
            k_scales.view(),
            v_scales.view(),
            PagedKvScatterParams {
                num_tokens,
                n_kv_heads,
                head_dim,
                block_size: 1,
            },
        )?;
        Ok(())
    }

    /// Encodes GPU-direct paged GQA attention over `layer`'s FP8 E4M3 buffers using
    /// [`SharedPagedInferOps::paged_gqa_decode_fp8`] (`block_size = 1`, fixed-address
    /// `block_tables` / `query_seq_idx` / `query_kv_len` for CUDA Graph replay).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if `dtype != KvDType::Fp8E4m3` or propagates
    /// backend dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_attend_fp8_paged(
        &self,
        batch: &mut B::Batch,
        paged_ops: &SharedPagedInferOps<B>,
        layer: usize,
        q_bf16: B::View<'_>,
        block_tables: B::View<'_>,
        query_seq_idx: B::View<'_>,
        query_kv_len: B::View<'_>,
        out_bf16: B::View<'_>,
        num_queries: u32,
        n_heads: u32,
        max_blocks_per_seq: u32,
        scale: f32,
    ) -> Result<()> {
        let ldtype = self.layer_dtype(layer)?;
        if ldtype != KvDType::Fp8E4m3 {
            return Err(ModelKitError::InvalidConfig(format!(
                "encode_attend_fp8_paged requires KvDType::Fp8E4m3 on layer {layer}, got \
                 {ldtype:?}"
            )));
        }
        let k_pool = self.layer_k(layer)?;
        let v_pool = self.layer_v(layer)?;
        let k_scales = self.layer_k_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing FP8 k_scales buffer".to_owned())
        })?;
        let v_scales = self.layer_v_scales(layer)?.ok_or_else(|| {
            ModelKitError::InvalidConfig("missing FP8 v_scales buffer".to_owned())
        })?;
        let n_kv_heads = u32::try_from(self.config.num_kv_heads).map_err(|_| {
            ModelKitError::InvalidConfig("num_kv_heads exceeds u32::MAX".to_owned())
        })?;
        let head_dim = u32::try_from(self.config.head_dim)
            .map_err(|_| ModelKitError::InvalidConfig("head_dim exceeds u32::MAX".to_owned()))?;
        paged_ops.paged_gqa_decode_fp8(
            batch,
            q_bf16,
            k_pool.view(),
            v_pool.view(),
            k_scales.view(),
            v_scales.view(),
            block_tables,
            query_seq_idx,
            query_kv_len,
            out_bf16,
            PagedGqaDecodeParams {
                num_queries,
                n_heads,
                n_kv_heads,
                head_dim,
                max_blocks_per_seq,
                block_size: 1,
                scale,
                _pad: 0,
            },
        )?;
        Ok(())
    }

    /// Encodes GPU-direct per-tensor FP8 E4M3 quantization of a contiguous BF16 K/V slice into
    /// `layer`'s `k`/`v` buffers at `start_pos` using [`SharedFp8TrainOps::quant_amax_bf16`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if `dtype != KvDType::Fp8E4m3` or propagates
    /// bounds/dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_quant_fp8_tensor_slice(
        &self,
        batch: &mut B::Batch,
        fp8_ops: &SharedFp8TrainOps<B>,
        layer: usize,
        k_bf16: B::View<'_>,
        v_bf16: B::View<'_>,
        k_scale_in: B::View<'_>,
        v_scale_in: B::View<'_>,
        k_amax_out: B::View<'_>,
        v_amax_out: B::View<'_>,
        start_pos: usize,
        num_tokens: usize,
    ) -> Result<()> {
        let ldtype = self.layer_dtype(layer)?;
        if ldtype != KvDType::Fp8E4m3 {
            return Err(ModelKitError::InvalidConfig(format!(
                "encode_quant_fp8_tensor_slice requires KvDType::Fp8E4m3 on layer {layer}, got \
                 {ldtype:?}"
            )));
        }
        let cap = self.layer_capacity(layer)?;
        if start_pos.saturating_add(num_tokens) > cap {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: start_pos.saturating_add(num_tokens),
                capacity: cap,
            });
        }
        let row_bytes = self.layer_row_bytes(layer)?;
        let offset = start_pos.checked_mul(row_bytes).ok_or_else(|| {
            ModelKitError::InvalidInput("FP8 KV slice offset overflow".to_owned())
        })?;
        let count = num_tokens
            .checked_mul(self.config.row_elements())
            .ok_or_else(|| ModelKitError::InvalidInput("FP8 KV count overflow".to_owned()))?;
        let k_dst = self.layer_k(layer)?.slice(offset, count)?;
        let v_dst = self.layer_v(layer)?.slice(offset, count)?;
        fp8_ops.quant_amax_bf16(
            batch,
            k_bf16,
            k_dst,
            k_scale_in,
            k_amax_out,
            count,
            Fp8Format::E4m3,
        )?;
        fp8_ops.quant_amax_bf16(
            batch,
            v_bf16,
            v_dst,
            v_scale_in,
            v_amax_out,
            count,
            Fp8Format::E4m3,
        )?;
        Ok(())
    }
}

fn bytes_to_bf16_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect()
}

fn bytes_to_f16_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16::from_le_bytes(c).to_f32())
        .collect()
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}
