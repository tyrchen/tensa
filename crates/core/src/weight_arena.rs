//! Zero-`unsafe`, direct-`pread` unified weight-arena builder (`clade:DES-509`, `clade:PLAN-119`).
//!
//! Packs hundreds of model tensors from a [`SafetensorsRepo`] (or caller-owned byte blobs) into
//! **one** 256-byte-aligned [`DeviceBuffer`] via direct `pread`, eliminating `memmap2` virtual
//! memory bloat and minimizing GPU buffer-binding / residency-set overhead on macOS and iOS.
#![forbid(unsafe_code)]

use half::{bf16, f16};
use safetensors::Dtype as StDtype;

use crate::{
    arena::ARENA_ALIGN,
    device::{Backend, DeviceBuffer, Placement},
    error::{BackendError, Result},
    memory_guard::{CrossProcessMemoryGuard, MemoryReservation},
    shared_arena::{HashingArenaWriter, SharedArenaCache},
    weights::SafetensorsRepo,
};

/// 256-byte-aligned byte span inside a unified weight arena buffer built by
/// [`UnifiedArenaBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaWeightSpan {
    /// 256-byte-aligned byte offset from the base of the arena buffer.
    pub offset: usize,
    /// Logical byte length of the tensor (or concatenated tensor group).
    pub len_bytes: usize,
}

impl ArenaWeightSpan {
    /// Borrows this span from `arena` as a bounds-checked device view.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the span is out of bounds for `arena`.
    #[inline]
    pub fn view<B: Backend>(self, arena: &B::Buffer) -> Result<B::View<'_>> {
        arena.slice(self.offset, self.len_bytes)
    }
}

#[derive(Debug)]
enum ArenaChunk {
    PreadRaw {
        shard_idx: usize,
        file_offset: u64,
        len_bytes: usize,
    },
    PreadToF16 {
        shard_idx: usize,
        file_offset: u64,
        src_len: usize,
        src_dtype: StDtype,
        name: String,
    },
    PreadToBf16 {
        shard_idx: usize,
        file_offset: u64,
        src_len: usize,
        src_dtype: StDtype,
    },
    Owned(Vec<u8>),
}

impl ArenaChunk {
    const fn out_len(&self) -> usize {
        match self {
            Self::PreadRaw { len_bytes, .. } => *len_bytes,
            Self::PreadToF16 {
                src_len, src_dtype, ..
            } => match src_dtype {
                StDtype::F32 => *src_len / 2,
                _ => *src_len,
            },
            Self::PreadToBf16 {
                src_len, src_dtype, ..
            } => match src_dtype {
                StDtype::F32 => *src_len / 2,
                StDtype::F8_E4M3 => *src_len * 2,
                _ => *src_len,
            },
            Self::Owned(v) => v.len(),
        }
    }

    const fn needs_repo(&self) -> bool {
        !matches!(self, Self::Owned(_))
    }
}

/// Two-phase builder that packs tensors and pre-formatted byte blobs into one 256-byte-aligned
/// GPU buffer via direct `pread` without `mmap` or double buffering.
#[derive(Debug, Default)]
pub struct UnifiedArenaBuilder {
    entries: Vec<(usize, Vec<ArenaChunk>)>,
    cursor: usize,
}

impl UnifiedArenaBuilder {
    /// Creates an empty arena builder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            cursor: 0,
        }
    }

    /// Current planned byte size of the arena buffer.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.cursor
    }

    /// Plans a single caller-owned byte blob at the next 256-byte-aligned offset.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Allocation`] on byte-offset overflow.
    pub fn push_owned_bytes(&mut self, bytes: Vec<u8>) -> Result<ArenaWeightSpan> {
        self.push_chunks(vec![ArenaChunk::Owned(bytes)])
    }

    /// Plans one or more tensors from `repo` concatenated verbatim (no dtype conversion) via
    /// direct `pread` at the next 256-byte-aligned offset.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if any tensor is missing, or
    /// [`BackendError::Allocation`] on byte-offset overflow.
    pub fn push_raw_tensors(
        &mut self,
        repo: &SafetensorsRepo,
        names: &[&str],
    ) -> Result<ArenaWeightSpan> {
        let mut chunks = Vec::with_capacity(names.len());
        for &name in names {
            let meta = repo.meta(name).ok_or_else(|| BackendError::InvalidArgs {
                kernel: "UnifiedArenaBuilder::push_raw_tensors",
                reason: format!("missing tensor '{name}'"),
            })?;
            chunks.push(ArenaChunk::PreadRaw {
                shard_idx: meta.shard_idx,
                file_offset: meta.file_offset as u64,
                len_bytes: meta.len_bytes,
            });
        }
        self.push_chunks(chunks)
    }

    /// Plans one or more floating-point tensors (`F16`, `BF16`, or `F32`) from `repo` as
    /// concatenated native `F16` bytes (`F16` tensors use zero-conversion direct `pread`; `BF16`
    /// and `F32` tensors are validated against overflow/NaN during [`Self::build`]).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if any tensor is missing or has an unsupported dtype.
    pub fn push_tensors_as_f16(
        &mut self,
        repo: &SafetensorsRepo,
        names: &[&str],
    ) -> Result<ArenaWeightSpan> {
        let mut chunks = Vec::with_capacity(names.len());
        for &name in names {
            let meta = repo.meta(name).ok_or_else(|| BackendError::InvalidArgs {
                kernel: "UnifiedArenaBuilder::push_tensors_as_f16",
                reason: format!("missing tensor '{name}'"),
            })?;
            match meta.dtype {
                StDtype::F16 => chunks.push(ArenaChunk::PreadRaw {
                    shard_idx: meta.shard_idx,
                    file_offset: meta.file_offset as u64,
                    len_bytes: meta.len_bytes,
                }),
                StDtype::BF16 | StDtype::F32 => chunks.push(ArenaChunk::PreadToF16 {
                    shard_idx: meta.shard_idx,
                    file_offset: meta.file_offset as u64,
                    src_len: meta.len_bytes,
                    src_dtype: meta.dtype,
                    name: name.to_owned(),
                }),
                other => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "UnifiedArenaBuilder::push_tensors_as_f16",
                        reason: format!("expected F16/BF16/F32 tensor '{name}', got {other:?}"),
                    });
                }
            }
        }
        self.push_chunks(chunks)
    }

    /// Plans one or more floating-point tensors (`BF16`, `F16`, `F32`, or `F8_E4M3`) from `repo`
    /// as concatenated native `BF16` bytes (`BF16` tensors use zero-conversion direct `pread`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if any tensor is missing or has an unsupported dtype.
    pub fn push_tensors_as_bf16(
        &mut self,
        repo: &SafetensorsRepo,
        names: &[&str],
    ) -> Result<ArenaWeightSpan> {
        let mut chunks = Vec::with_capacity(names.len());
        for &name in names {
            let meta = repo.meta(name).ok_or_else(|| BackendError::InvalidArgs {
                kernel: "UnifiedArenaBuilder::push_tensors_as_bf16",
                reason: format!("missing tensor '{name}'"),
            })?;
            match meta.dtype {
                StDtype::BF16 => chunks.push(ArenaChunk::PreadRaw {
                    shard_idx: meta.shard_idx,
                    file_offset: meta.file_offset as u64,
                    len_bytes: meta.len_bytes,
                }),
                StDtype::F16 | StDtype::F32 | StDtype::F8_E4M3 => {
                    chunks.push(ArenaChunk::PreadToBf16 {
                        shard_idx: meta.shard_idx,
                        file_offset: meta.file_offset as u64,
                        src_len: meta.len_bytes,
                        src_dtype: meta.dtype,
                    });
                }
                other => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "UnifiedArenaBuilder::push_tensors_as_bf16",
                        reason: format!(
                            "expected BF16/F16/F32/F8_E4M3 tensor '{name}', got {other:?}"
                        ),
                    });
                }
            }
        }
        self.push_chunks(chunks)
    }

    /// Materializes the planned arena into one [`Placement::Host`] device buffer on `dev`,
    /// returning `(buffer, logical_total_bytes)`.
    ///
    /// Pass `Some(repo)` whenever any `push_*_tensors` method was called, or `None` for
    /// owned-bytes-only arenas.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on missing `repo`, allocation failure, I/O error, or FP16
    /// conversion overflow.
    pub fn build<B: Backend>(
        self,
        dev: &B,
        repo: Option<&SafetensorsRepo>,
    ) -> Result<(B::Buffer, usize)> {
        let total = self.cursor;
        let alloc_bytes = total.max(16);
        let _reservation = CrossProcessMemoryGuard::default().reserve(
            dev.memory_telemetry().as_ref(),
            alloc_bytes as u64,
            "UnifiedArenaBuilder::build",
            None,
        )?;
        dev.check_memory_available(alloc_bytes as u64, "UnifiedArenaBuilder::build")?;
        let mut buf = dev.alloc_buffer(alloc_bytes, Placement::Host)?;
        let dst = buf.as_mut_bytes()?;
        self.write_into_slice(&mut dst[..total], repo)?;
        Ok((buf, total))
    }

    /// Materializes (or reuses) the planned arena as a 16 KiB page-aligned immutable file in
    /// `cache` keyed by `cache_key`, then maps it zero-copy via [`Backend::map_readonly_file`]
    /// (`clade:RFC-169`, `clade:DES-577` Scheme B).
    ///
    /// Multiple processes passing the same `cache_key` share the exact same physical DRAM pages
    /// on Apple Silicon unified memory, and cross-process memory reservations deduplicate by
    /// `cache_key` so peers are not double-charged.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid key, insufficient memory, missing `repo`, I/O error,
    /// or FP16 conversion overflow.
    pub fn build_shared<B: Backend>(
        self,
        dev: &B,
        repo: Option<&SafetensorsRepo>,
        cache: &SharedArenaCache,
        cache_key: &str,
    ) -> Result<(B::Buffer, usize, Option<MemoryReservation>)> {
        let total = self.cursor;
        let reservation = CrossProcessMemoryGuard::default().reserve(
            dev.memory_telemetry().as_ref(),
            total as u64,
            cache_key,
            Some(cache_key),
        )?;
        let (arena_path, _meta) = cache.get_or_materialize(cache_key, total, |writer| {
            self.write_into_writer(writer, repo)
        })?;
        let buf = dev.map_readonly_file(&arena_path, 0, total)?;
        Ok((buf, total, reservation))
    }

    fn write_into_writer(
        self,
        writer: &mut HashingArenaWriter<'_>,
        repo: Option<&SafetensorsRepo>,
    ) -> Result<()> {
        let mut raw_scratch = Vec::new();
        let mut conv_scratch = Vec::new();
        for (offset, chunks) in self.entries {
            let cur = writer.written();
            if offset > cur {
                writer.write_zeros(offset - cur)?;
            }
            for chunk in chunks {
                let out_len = chunk.out_len();
                if chunk.needs_repo() && repo.is_none() {
                    return Err(BackendError::InvalidArgs {
                        kernel: "UnifiedArenaBuilder::build_shared",
                        reason: "SafetensorsRepo is required to materialize pread tensor entries"
                            .to_owned(),
                    });
                }
                match chunk {
                    ArenaChunk::Owned(bytes) => {
                        writer.write_bytes(&bytes)?;
                    }
                    ArenaChunk::PreadRaw {
                        shard_idx,
                        file_offset,
                        len_bytes,
                    } => {
                        if len_bytes > 0 {
                            let repo = repo.ok_or_else(|| BackendError::InvalidArgs {
                                kernel: "UnifiedArenaBuilder::build_shared",
                                reason: "missing SafetensorsRepo".to_owned(),
                            })?;
                            raw_scratch.resize(len_bytes, 0);
                            repo.read_slice_at(shard_idx, file_offset, &mut raw_scratch)?;
                            writer.write_bytes(&raw_scratch)?;
                        }
                    }
                    ArenaChunk::PreadToF16 {
                        shard_idx,
                        file_offset,
                        src_len,
                        src_dtype,
                        name,
                    } => {
                        let repo = repo.ok_or_else(|| BackendError::InvalidArgs {
                            kernel: "UnifiedArenaBuilder::build_shared",
                            reason: "missing SafetensorsRepo".to_owned(),
                        })?;
                        raw_scratch.resize(src_len, 0);
                        repo.read_slice_at(shard_idx, file_offset, &mut raw_scratch)?;
                        conv_scratch.resize(out_len, 0);
                        convert_to_f16(&name, src_dtype, &raw_scratch, &mut conv_scratch)?;
                        writer.write_bytes(&conv_scratch)?;
                    }
                    ArenaChunk::PreadToBf16 {
                        shard_idx,
                        file_offset,
                        src_len,
                        src_dtype,
                    } => {
                        let repo = repo.ok_or_else(|| BackendError::InvalidArgs {
                            kernel: "UnifiedArenaBuilder::build_shared",
                            reason: "missing SafetensorsRepo".to_owned(),
                        })?;
                        raw_scratch.resize(src_len, 0);
                        repo.read_slice_at(shard_idx, file_offset, &mut raw_scratch)?;
                        conv_scratch.resize(out_len, 0);
                        convert_to_bf16(src_dtype, &raw_scratch, &mut conv_scratch)?;
                        writer.write_bytes(&conv_scratch)?;
                    }
                }
            }
        }
        let cur = writer.written();
        if self.cursor > cur {
            writer.write_zeros(self.cursor - cur)?;
        }
        Ok(())
    }

    /// Materializes the planned arena into a host `Vec<u8>` (useful for CPU testing or
    /// serialization).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on missing `repo`, I/O error, or FP16 conversion overflow.
    pub fn build_into_vec(self, repo: Option<&SafetensorsRepo>) -> Result<Vec<u8>> {
        let mut out = vec![0_u8; self.cursor];
        self.write_into_slice(&mut out, repo)?;
        Ok(out)
    }

    fn push_chunks(&mut self, chunks: Vec<ArenaChunk>) -> Result<ArenaWeightSpan> {
        let offset = align_up(self.cursor, ARENA_ALIGN).ok_or_else(|| {
            BackendError::Allocation("UnifiedArenaBuilder cursor alignment overflow".to_owned())
        })?;
        let mut len_bytes = 0_usize;
        for chunk in &chunks {
            len_bytes = len_bytes.checked_add(chunk.out_len()).ok_or_else(|| {
                BackendError::Allocation("UnifiedArenaBuilder span length overflow".to_owned())
            })?;
        }
        let next_cursor = offset.checked_add(len_bytes.max(16)).ok_or_else(|| {
            BackendError::Allocation("UnifiedArenaBuilder cursor overflow".to_owned())
        })?;
        self.entries.push((offset, chunks));
        self.cursor = next_cursor;
        Ok(ArenaWeightSpan { offset, len_bytes })
    }

    fn write_into_slice(self, dst: &mut [u8], repo: Option<&SafetensorsRepo>) -> Result<()> {
        let mut scratch = Vec::new();
        for (offset, chunks) in self.entries {
            let mut pos = offset;
            for chunk in chunks {
                let out_len = chunk.out_len();
                if chunk.needs_repo() && repo.is_none() {
                    return Err(BackendError::InvalidArgs {
                        kernel: "UnifiedArenaBuilder::build",
                        reason: "SafetensorsRepo is required to materialize pread tensor entries"
                            .to_owned(),
                    });
                }
                match chunk {
                    ArenaChunk::Owned(bytes) => {
                        dst[pos..pos + bytes.len()].copy_from_slice(&bytes);
                    }
                    ArenaChunk::PreadRaw {
                        shard_idx,
                        file_offset,
                        len_bytes,
                    } => {
                        if len_bytes > 0 {
                            let repo = repo.ok_or_else(|| BackendError::InvalidArgs {
                                kernel: "UnifiedArenaBuilder::build",
                                reason: "missing SafetensorsRepo".to_owned(),
                            })?;
                            repo.read_slice_at(
                                shard_idx,
                                file_offset,
                                &mut dst[pos..pos + len_bytes],
                            )?;
                        }
                    }
                    ArenaChunk::PreadToF16 {
                        shard_idx,
                        file_offset,
                        src_len,
                        src_dtype,
                        name,
                    } => {
                        let repo = repo.ok_or_else(|| BackendError::InvalidArgs {
                            kernel: "UnifiedArenaBuilder::build",
                            reason: "missing SafetensorsRepo".to_owned(),
                        })?;
                        scratch.resize(src_len, 0);
                        repo.read_slice_at(shard_idx, file_offset, &mut scratch)?;
                        convert_to_f16(&name, src_dtype, &scratch, &mut dst[pos..pos + out_len])?;
                    }
                    ArenaChunk::PreadToBf16 {
                        shard_idx,
                        file_offset,
                        src_len,
                        src_dtype,
                    } => {
                        let repo = repo.ok_or_else(|| BackendError::InvalidArgs {
                            kernel: "UnifiedArenaBuilder::build",
                            reason: "missing SafetensorsRepo".to_owned(),
                        })?;
                        scratch.resize(src_len, 0);
                        repo.read_slice_at(shard_idx, file_offset, &mut scratch)?;
                        convert_to_bf16(src_dtype, &scratch, &mut dst[pos..pos + out_len])?;
                    }
                }
                pos += out_len;
            }
        }
        Ok(())
    }
}

#[inline]
const fn align_up(val: usize, align: usize) -> Option<usize> {
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

fn convert_to_f16(name: &str, dtype: StDtype, src: &[u8], dst: &mut [u8]) -> Result<()> {
    let mut has_non_finite = false;
    match dtype {
        StDtype::BF16 => {
            for (dst_pair, &src_pair) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<2>().0)
            {
                let v = bf16::from_le_bytes(src_pair).to_f32();
                let h = f16::from_f32(v);
                has_non_finite |= !h.is_finite();
                *dst_pair = h.to_le_bytes();
            }
        }
        StDtype::F32 => {
            for (dst_pair, &src_quad) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<4>().0)
            {
                let v = f32::from_le_bytes(src_quad);
                let h = f16::from_f32(v);
                has_non_finite |= !h.is_finite();
                *dst_pair = h.to_le_bytes();
            }
        }
        other => {
            return Err(BackendError::InvalidArgs {
                kernel: "UnifiedArenaBuilder::convert_to_f16",
                reason: format!("unsupported source dtype {other:?} for '{name}'"),
            });
        }
    }
    if has_non_finite {
        return Err(BackendError::InvalidArgs {
            kernel: "UnifiedArenaBuilder::convert_to_f16",
            reason: format!("FP16 overflow/NaN while converting '{name}' from {dtype:?}"),
        });
    }
    Ok(())
}

fn convert_to_bf16(dtype: StDtype, src: &[u8], dst: &mut [u8]) -> Result<()> {
    match dtype {
        StDtype::F16 => {
            for (dst_pair, &src_pair) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<2>().0)
            {
                let v = f16::from_le_bytes(src_pair).to_f32();
                *dst_pair = bf16::from_f32(v).to_le_bytes();
            }
        }
        StDtype::F32 => {
            for (dst_pair, &src_quad) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<4>().0)
            {
                let v = f32::from_le_bytes(src_quad);
                *dst_pair = bf16::from_f32(v).to_le_bytes();
            }
        }
        StDtype::F8_E4M3 => {
            for (dst_pair, &b) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src.iter()) {
                *dst_pair = crate::fp8::f8e4m3_to_bf16(b).to_le_bytes();
            }
        }
        other => {
            return Err(BackendError::InvalidArgs {
                kernel: "UnifiedArenaBuilder::convert_to_bf16",
                reason: format!("unsupported source dtype {other:?}"),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::expect_used)]
mod tests {
    use std::collections::HashMap;

    use safetensors::tensor::TensorView;

    use super::*;

    #[test]
    fn unified_arena_builder_packs_pread_and_converted_tensors_with_256b_alignment() {
        let f16_vals = [f16::from_f32(1.5), f16::from_f32(-2.25)];
        let f16_bytes: Vec<u8> = f16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f32_vals = [3.0_f32, -4.5_f32];
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let raw_bytes = [0xAA_u8; 10];

        let mut views = HashMap::new();
        views.insert(
            "w_f16",
            TensorView::new(StDtype::F16, vec![2], &f16_bytes).expect("f16 view"),
        );
        views.insert(
            "w_f32",
            TensorView::new(StDtype::F32, vec![2], &f32_bytes).expect("f32 view"),
        );
        views.insert(
            "w_raw",
            TensorView::new(StDtype::U8, vec![10], &raw_bytes).expect("raw view"),
        );
        let serialized = safetensors::serialize(&views, None).expect("serialize safetensors");

        let tmp = std::env::temp_dir().join(format!(
            "tensa_core_arena_pack_{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&tmp, &serialized).expect("write temp safetensors");
        let repo = SafetensorsRepo::open_file(&tmp).expect("open SafetensorsRepo");

        let mut builder = UnifiedArenaBuilder::new();
        let span_raw = builder
            .push_raw_tensors(&repo, &["w_raw"])
            .expect("push raw");
        let span_f16 = builder
            .push_tensors_as_f16(&repo, &["w_f16", "w_f32"])
            .expect("push as f16");
        let span_bf16 = builder
            .push_tensors_as_bf16(&repo, &["w_f16"])
            .expect("push as bf16");
        let span_owned = builder
            .push_owned_bytes(vec![0x55_u8; 7])
            .expect("push owned");

        assert_eq!(span_raw.offset, 0);
        assert_eq!(span_raw.len_bytes, 10);
        assert_eq!(span_f16.offset, ARENA_ALIGN);
        assert_eq!(span_f16.len_bytes, 8);
        assert_eq!(span_bf16.offset, ARENA_ALIGN * 2);
        assert_eq!(span_bf16.len_bytes, 4);
        assert_eq!(span_owned.offset, ARENA_ALIGN * 3);
        assert_eq!(span_owned.len_bytes, 7);

        let packed = builder.build_into_vec(Some(&repo)).expect("build_into_vec");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(&packed[0..10], &raw_bytes);

        let decoded_f16: Vec<f32> = packed[span_f16.offset..span_f16.offset + span_f16.len_bytes]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect();
        assert_eq!(decoded_f16, vec![1.5, -2.25, 3.0, -4.5]);

        let decoded_bf16: Vec<f32> = packed
            [span_bf16.offset..span_bf16.offset + span_bf16.len_bytes]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect();
        assert_eq!(decoded_bf16, vec![1.5, -2.25]);

        assert_eq!(
            &packed[span_owned.offset..span_owned.offset + span_owned.len_bytes],
            &[0x55_u8; 7]
        );
    }

    #[test]
    fn unified_arena_builder_rejects_f16_overflow() {
        let huge = [100_000.0_f32];
        let huge_bytes: Vec<u8> = huge.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut views = HashMap::new();
        views.insert(
            "huge",
            TensorView::new(StDtype::F32, vec![1], &huge_bytes).expect("huge view"),
        );
        let serialized = safetensors::serialize(&views, None).expect("serialize");
        let tmp = std::env::temp_dir().join(format!(
            "tensa_core_arena_overflow_{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&tmp, &serialized).expect("write");
        let repo = SafetensorsRepo::open_file(&tmp).expect("open");

        let mut builder = UnifiedArenaBuilder::new();
        let _ = builder
            .push_tensors_as_f16(&repo, &["huge"])
            .expect("plan huge");
        assert!(builder.build_into_vec(Some(&repo)).is_err());
        let _ = std::fs::remove_file(&tmp);
    }
}
