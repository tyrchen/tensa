//! Pre-allocated GPU hybrid state cache, speculative verify rollback trace, and static
//! [`ScratchArena<B>`] layout (`clade:DES-398` Phases M2 + M3).
//!
//! Zero per-token GPU allocations: every intermediate activation across all 40 decoder layers +
//! Lightning MTP head maps to a compile-time-known 256-byte-aligned [`ArenaSlot`], and every
//! recurrent/conv/KV/indexer state lives in pre-allocated `Placement::Device` GPU buffers.

mod clone_ops;
mod layer;
mod lifecycle;
mod model_cache;
mod scratch;

pub use layer::{DFlash2TailContext, LayerCache};
pub use model_cache::ModelCache;
pub use scratch::{GdnLayerVerifyTrace, Scratch, VerifyTrace};

/// Maximum tokens written in a single paged QSA step (`4096 * 4 B = 16 KiB` per layer).
pub const MAX_PAGED_WRITE_SLOTS: usize = 4096;

/// Storage precision for Gated DeltaNet recurrent states `[Hv, Dv, Dk]`.
///
/// Recurrence math always runs in FP32 registers:
/// - `Fp32`: lossless FP32 storage (`4 bytes/elem`, `60 MiB/session`).
/// - `Fp16`: half-bandwidth FP16 storage (`2 bytes/elem`, `30 MiB/session`, CUDA SM80+).
/// - `Int8PerRow`: quarter-bandwidth per-`[Hv, Dv]`-row INT8 storage with inline trailing FP16
///   scales (`1.0156 bytes/elem`, `15.23 MiB/session`, Metal 4 & CUDA SM80+, `clade:RFC-129` M0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GdnStateDtype {
    /// Lossless FP32 storage (`4 bytes/elem`, default).
    #[default]
    Fp32,
    /// Opt-in FP16 storage with FP32 register accumulation (`2 bytes/elem`, CUDA SM80+).
    Fp16,
    /// Opt-in Per-Row INT8 storage with inline trailing FP16 row scales (`clade:RFC-129` M0).
    Int8PerRow,
}

impl GdnStateDtype {
    /// Parses `TENSA_GDN_STATE_DTYPE` strings (`"fp32"`, `"fp16"`, `"int8"`, `"int8_per_row"`).
    #[must_use]
    pub fn from_env_str(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("fp32") {
            Some(Self::Fp32)
        } else if s.eq_ignore_ascii_case("fp16") {
            Some(Self::Fp16)
        } else if s.eq_ignore_ascii_case("int8") || s.eq_ignore_ascii_case("int8_per_row") {
            Some(Self::Int8PerRow)
        } else {
            None
        }
    }

    /// Total byte size of ONE GDN layer recurrent state buffer `[hv, dv, dk]`.
    #[must_use]
    pub const fn state_bytes(self, hv: usize, dv: usize, dk: usize) -> Option<usize> {
        let Some(rows) = hv.checked_mul(dv) else {
            return None;
        };
        match self {
            Self::Fp32 => match rows.checked_mul(dk) {
                Some(elems) => elems.checked_mul(4),
                None => None,
            },
            Self::Fp16 => match rows.checked_mul(dk) {
                Some(elems) => elems.checked_mul(2),
                None => None,
            },
            Self::Int8PerRow => match dk.checked_add(2) {
                Some(row_bytes) => rows.checked_mul(row_bytes),
                None => None,
            },
        }
    }

    /// Returns `true` when recurrent states are stored in FP16.
    #[must_use]
    pub const fn is_fp16(self) -> bool {
        matches!(self, Self::Fp16)
    }

    /// Returns `true` when recurrent states are stored in Per-Row INT8.
    #[must_use]
    pub const fn is_int8(self) -> bool {
        matches!(self, Self::Int8PerRow)
    }

    /// Returns `true` for any compressed recurrent state (`Fp16` or `Int8PerRow`).
    #[must_use]
    pub const fn is_compact(self) -> bool {
        !matches!(self, Self::Fp32)
    }

    /// Compact kernel dispatch code (`0 = Fp32`, `1 = Fp16`, `2 = Int8PerRow`).
    #[must_use]
    pub const fn storage_mode(self) -> u8 {
        match self {
            Self::Fp32 => 0,
            Self::Fp16 => 1,
            Self::Int8PerRow => 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::GdnStateDtype;

    #[test]
    fn test_should_compute_gdn_state_bytes_and_parse_env_dtype() {
        assert_eq!(
            GdnStateDtype::Fp32.state_bytes(32, 128, 128),
            Some(2_097_152)
        );
        assert_eq!(
            GdnStateDtype::Fp16.state_bytes(32, 128, 128),
            Some(1_048_576)
        );
        assert_eq!(
            GdnStateDtype::Int8PerRow.state_bytes(32, 128, 128),
            Some(532_480)
        );
        assert_eq!(
            GdnStateDtype::from_env_str("fp32"),
            Some(GdnStateDtype::Fp32)
        );
        assert_eq!(
            GdnStateDtype::from_env_str("fp16"),
            Some(GdnStateDtype::Fp16)
        );
        assert_eq!(
            GdnStateDtype::from_env_str("int8"),
            Some(GdnStateDtype::Int8PerRow)
        );
        assert_eq!(
            GdnStateDtype::from_env_str("int8_per_row"),
            Some(GdnStateDtype::Int8PerRow)
        );
        assert_eq!(GdnStateDtype::from_env_str("unknown"), None);
        assert_eq!(GdnStateDtype::Int8PerRow.storage_mode(), 2);
        assert!(GdnStateDtype::Int8PerRow.is_compact());
        assert!(GdnStateDtype::Fp16.is_compact());
        assert!(!GdnStateDtype::Fp32.is_compact());
    }

    #[test]
    fn test_should_keep_1m_q4_paged_memory_budget_under_1_gib() {
        use crate::engine::paged_kv::{PAGE_TOKENS, q4_page_bytes};
        // Qwen4-35B-A3B exact dimensions:
        // 30 GDN layers + 10 QSA layers (HK=2, D=256, r=4, idx_d=128), max_ctx = 1,048,576,
        // hot_pages = 256 (16,384 hot tokens per QSA layer).
        let max_ctx: usize = 1_048_576;
        let hot_pages: usize = 256;
        let gdn_layers: usize = 30;
        let qsa_layers: usize = 10;

        let page_bytes = q4_page_bytes(2, 256).expect("valid page bytes");
        assert_eq!(page_bytes, 40_960);
        assert_eq!(page_bytes % 4096, 0);

        let gdn_bytes = gdn_layers
            * (GdnStateDtype::Fp16.state_bytes(32, 128, 128).expect("gdn") + 2 * 3 * 8192 * 2);
        let q4_pool_bytes = qsa_layers * hot_pages * page_bytes;
        let max_blocks = max_ctx / 4 + 2;
        let idx_q8_bytes = qsa_layers * max_blocks * (128 + 2);
        let page_table_bytes = qsa_layers * (max_ctx / PAGE_TOKENS as usize) * 4;
        let total_cache_bytes = gdn_bytes + q4_pool_bytes + idx_q8_bytes + page_table_bytes;
        // Must stay comfortably below 1 GiB (1,073,741,824 B), leaving > 500 MiB for scratch/MTP.
        assert!(
            total_cache_bytes < 550 * 1024 * 1024,
            "1M Q4 paged cache bytes {total_cache_bytes} exceeded 550 MiB target"
        );
    }

    #[test]
    fn test_should_trim_dflash2_tail_context_to_sliding_window() {
        let mut tail = super::DFlash2TailContext::new(4);
        tail.push_features(&[1, 2, 3, 4, 5, 6, 7, 8], 3);
        tail.push_features(&[9, 10, 11, 12, 13, 14, 15, 16], 3);
        assert_eq!(
            tail.bf16_features,
            vec![5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        );
        tail.push_tokens(&[10, 20, 30], 3);
        tail.push_tokens(&[40, 50], 3);
        assert_eq!(tail.recent_tokens, vec![30, 40, 50]);
    }
}
