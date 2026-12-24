//! Zero-copy `mmap`-backed pre-tokenized SFT dataset cache stored in standard `.safetensors`
//! format (`*.tok.safetensors`).
//!
//! Layout inside a single `.tok.safetensors` file:
//! - Tensor `input_ids`: `U32`, shape `[total_tokens]`
//! - Tensor `targets`:   `U32`, shape `[total_tokens]` (`CCE_IGNORE_INDEX` for masked prompt
//!   tokens)
//! - Tensor `offsets`:   `U64`, shape `[num_examples + 1]` (monotonic prefix sums into `input_ids`)
//! - JSON header `__metadata__`: `format_version`, `source_blake3`, `tokenizer_blake3`,
//!   `template_blake3`, `max_seq_len`, `num_examples`, `total_tokens`, `total_supervised_tokens`,
//!   `p50_len`, `p95_len`, `max_len`.
//!
//! Because the file is a valid HuggingFace `safetensors` archive, it is inspectable by any Python
//! or Rust tool, supports instant header-only inspection (`read_header_meta`, `< 1 KiB` I/O) for
//! `tensa train --plan`, and provides `O(1)` random access via `memmap2` without parsing JSON or
//! re-running tokenization on subsequent runs.
#![deny(unsafe_code)]

use std::{
    collections::HashMap,
    fmt,
    fs::{self, File},
    io::{self, Read, Write},
    ops::Range,
    path::{Path, PathBuf},
};

use memmap2::Mmap;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::{
    data::{CausalExample, load_sft_dataset},
    error::{LmTrainError, Result},
    template::ChatTemplate,
};

/// Current `.tok.safetensors` metadata schema version.
pub const TOK_CACHE_FORMAT_VERSION: &str = "1";

/// Cache-key salt bumped whenever chat-template alignment or masking rules change so stale
/// auto-cached `.tok.safetensors` files are transparently rebuilt while keeping explicit
/// `TOK_CACHE_FORMAT_VERSION` files forward-compatible.
const TOKENIZATION_LOGIC_VERSION: &str = "chat-template-align-v2";

const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;
const FULL_HASH_THRESHOLD_BYTES: u64 = 16 * 1024 * 1024;
const SAMPLE_HASH_BYTES: usize = 256 * 1024;

/// Isolated safe wrapper around `memmap2::Mmap::map`.
///
/// Kept as the sole `unsafe` call site in `tensa-lm-train`; all other modules remain under
/// `#![forbid(unsafe_code)]`.
#[allow(unsafe_code, clippy::disallowed_types)]
fn map_readonly_file(file: &File) -> io::Result<Mmap> {
    // SAFETY:
    // 1. `file` is opened read-only for an immutable `.tok.safetensors` artifact written atomically
    //    via sibling temp-file + `sync_all` + `rename` (never mutated in place by `tensa`).
    // 2. Every tensor read through the returned `Mmap` uses validated byte ranges and safe
    //    `u32::from_le_bytes` / `u64::from_le_bytes` decoding with zero raw pointer casts or
    //    alignment assumptions.
    unsafe { Mmap::map(file) }
}

/// Returns `true` if `path` uses the `.tok.safetensors` pre-tokenized cache naming convention.
#[must_use]
pub fn is_tok_safetensors_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().ends_with(".tok.safetensors"))
}

/// Header metadata embedded inside a `.tok.safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TokenizedDatasetMeta {
    /// Format version (`"1"`).
    pub format_version: String,
    /// BLAKE3 fingerprint of the raw source dataset file or directory.
    pub source_blake3: String,
    /// BLAKE3 fingerprint of the tokenizer files.
    pub tokenizer_blake3: String,
    /// BLAKE3 fingerprint of the active chat template.
    pub template_blake3: String,
    /// Maximum sequence length used during tokenization.
    pub max_seq_len: usize,
    /// Number of tokenized examples stored in the archive.
    pub num_examples: usize,
    /// Total tokens across all examples (`input_ids.len()`).
    pub total_tokens: usize,
    /// Total supervised (non-masked) target tokens across all examples.
    pub total_supervised_tokens: usize,
    /// Median (`p50`) sequence length in tokens.
    pub p50_len: usize,
    /// 95th-percentile (`p95`) sequence length in tokens.
    pub p95_len: usize,
    /// Maximum sequence length observed across all examples.
    pub max_len: usize,
}

impl TokenizedDatasetMeta {
    fn to_header_map(&self) -> HashMap<String, String> {
        let mut map = HashMap::with_capacity(11);
        map.insert("format_version".to_owned(), self.format_version.clone());
        map.insert("source_blake3".to_owned(), self.source_blake3.clone());
        map.insert("tokenizer_blake3".to_owned(), self.tokenizer_blake3.clone());
        map.insert("template_blake3".to_owned(), self.template_blake3.clone());
        map.insert("max_seq_len".to_owned(), self.max_seq_len.to_string());
        map.insert("num_examples".to_owned(), self.num_examples.to_string());
        map.insert("total_tokens".to_owned(), self.total_tokens.to_string());
        map.insert(
            "total_supervised_tokens".to_owned(),
            self.total_supervised_tokens.to_string(),
        );
        map.insert("p50_len".to_owned(), self.p50_len.to_string());
        map.insert("p95_len".to_owned(), self.p95_len.to_string());
        map.insert("max_len".to_owned(), self.max_len.to_string());
        map
    }

    fn from_header_map(map: &HashMap<String, String>) -> Result<Self> {
        let get_str = |key: &str| -> Result<String> {
            map.get(key).cloned().ok_or_else(|| {
                LmTrainError::InvalidInput(format!("tok cache missing metadata key `{key}`"))
            })
        };
        let get_usize = |key: &str| -> Result<usize> {
            let raw = get_str(key)?;
            raw.parse::<usize>().map_err(|e| {
                LmTrainError::InvalidInput(format!("tok cache invalid `{key}`=`{raw}`: {e}"))
            })
        };
        let format_version = get_str("format_version")?;
        if format_version != TOK_CACHE_FORMAT_VERSION {
            return Err(LmTrainError::InvalidInput(format!(
                "unsupported tok cache format_version `{format_version}` (expected \
                 `{TOK_CACHE_FORMAT_VERSION}`)"
            )));
        }
        Ok(Self {
            format_version,
            source_blake3: get_str("source_blake3")?,
            tokenizer_blake3: get_str("tokenizer_blake3")?,
            template_blake3: get_str("template_blake3")?,
            max_seq_len: get_usize("max_seq_len")?,
            num_examples: get_usize("num_examples")?,
            total_tokens: get_usize("total_tokens")?,
            total_supervised_tokens: get_usize("total_supervised_tokens")?,
            p50_len: get_usize("p50_len")?,
            p95_len: get_usize("p95_len")?,
            max_len: get_usize("max_len")?,
        })
    }
}

/// Memory-mapped pre-tokenized SFT dataset with `O(1)` validated random access.
pub struct TokenizedDataset {
    mmap: Mmap,
    meta: TokenizedDatasetMeta,
    input_ids_range: Range<usize>,
    targets_range: Range<usize>,
    offsets_range: Range<usize>,
    num_examples: usize,
    total_tokens: usize,
}

impl fmt::Debug for TokenizedDataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TokenizedDataset")
            .field("num_examples", &self.num_examples)
            .field("total_tokens", &self.total_tokens)
            .field("mapped_bytes", &self.mmap.len())
            .field("meta", &self.meta)
            .finish()
    }
}

impl TokenizedDataset {
    /// Serializes `examples` into a `.tok.safetensors` file atomically (sibling temp file +
    /// `sync_all` + `rename`) and returns the computed [`TokenizedDatasetMeta`].
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] if `examples` is empty, lengths overflow, or filesystem writes
    /// fail.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn write_atomic(
        path: &Path,
        examples: &[CausalExample],
        source_blake3: &str,
        tokenizer_blake3: &str,
        template_blake3: &str,
        max_seq_len: usize,
    ) -> Result<TokenizedDatasetMeta> {
        if examples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "cannot write empty tokenized dataset".to_owned(),
            ));
        }

        let mut total_tokens = 0_usize;
        let mut total_supervised_tokens = 0_usize;
        let mut lengths = Vec::with_capacity(examples.len());
        for (i, ex) in examples.iter().enumerate() {
            if ex.input_ids.len() != ex.targets.len() || ex.input_ids.len() < 2 {
                return Err(LmTrainError::InvalidInput(format!(
                    "example {i} has invalid input_ids/targets lengths ({}, {})",
                    ex.input_ids.len(),
                    ex.targets.len()
                )));
            }
            let len = ex.input_ids.len();
            total_tokens = total_tokens.checked_add(len).ok_or_else(|| {
                LmTrainError::InvalidInput("total token count overflowed usize".to_owned())
            })?;
            total_supervised_tokens = total_supervised_tokens
                .checked_add(ex.supervised_tokens())
                .ok_or_else(|| {
                    LmTrainError::InvalidInput("supervised token count overflowed usize".to_owned())
                })?;
            lengths.push(len);
        }

        lengths.sort_unstable();
        let p50_len = percentile_sorted(&lengths, 50);
        let p95_len = percentile_sorted(&lengths, 95);
        let max_len = lengths.last().copied().unwrap_or(0);

        let meta = TokenizedDatasetMeta {
            format_version: TOK_CACHE_FORMAT_VERSION.to_owned(),
            source_blake3: source_blake3.to_owned(),
            tokenizer_blake3: tokenizer_blake3.to_owned(),
            template_blake3: template_blake3.to_owned(),
            max_seq_len,
            num_examples: examples.len(),
            total_tokens,
            total_supervised_tokens,
            p50_len,
            p95_len,
            max_len,
        };

        let mut input_bytes = Vec::with_capacity(total_tokens.saturating_mul(4));
        let mut target_bytes = Vec::with_capacity(total_tokens.saturating_mul(4));
        let mut offset_bytes = Vec::with_capacity((examples.len() + 1).saturating_mul(8));

        let mut cursor = 0_u64;
        offset_bytes.extend_from_slice(&cursor.to_le_bytes());
        for ex in examples {
            for &id in &ex.input_ids {
                input_bytes.extend_from_slice(&id.to_le_bytes());
            }
            for &tgt in &ex.targets {
                target_bytes.extend_from_slice(&tgt.to_le_bytes());
            }
            cursor = cursor
                .checked_add(ex.input_ids.len() as u64)
                .ok_or_else(|| {
                    LmTrainError::InvalidInput("offset overflow while packing tok cache".to_owned())
                })?;
            offset_bytes.extend_from_slice(&cursor.to_le_bytes());
        }

        let input_view = TensorView::new(StDtype::U32, vec![total_tokens], &input_bytes)
            .map_err(|e| LmTrainError::InvalidInput(format!("safetensors input_ids: {e}")))?;
        let target_view = TensorView::new(StDtype::U32, vec![total_tokens], &target_bytes)
            .map_err(|e| LmTrainError::InvalidInput(format!("safetensors targets: {e}")))?;
        let offset_view = TensorView::new(StDtype::U64, vec![examples.len() + 1], &offset_bytes)
            .map_err(|e| LmTrainError::InvalidInput(format!("safetensors offsets: {e}")))?;

        let serialized = safetensors::serialize(
            [
                ("input_ids", input_view),
                ("targets", target_view),
                ("offsets", offset_view),
            ],
            Some(meta.to_header_map()),
        )
        .map_err(|e| LmTrainError::InvalidInput(format!("safetensors serialize failed: {e}")))?;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let leaf = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("dataset.tok.safetensors");
        let tmp_path = path.with_file_name(format!(".{leaf}.tmp.{}", std::process::id()));
        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&serialized)?;
            file.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(meta)
    }

    /// Reads ONLY the JSON safetensors header from `path` (`< 1 KiB` I/O, zero `mmap`, zero tensor
    /// loading) to retrieve exact example count and sequence-length distribution stats.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] if the file is unreadable or not a valid `.tok.safetensors` file.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn read_header_meta(path: &Path) -> Result<TokenizedDatasetMeta> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < 8 {
            return Err(LmTrainError::InvalidInput(format!(
                "tok cache `{}` is truncated (< 8 bytes)",
                path.display()
            )));
        }
        let mut len_buf = [0_u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = usize::try_from(u64::from_le_bytes(len_buf)).map_err(|_| {
            LmTrainError::InvalidInput("tok cache header length overflow".to_owned())
        })?;
        if header_len == 0 || header_len > MAX_HEADER_BYTES {
            return Err(LmTrainError::InvalidInput(format!(
                "tok cache `{}` has invalid header length {header_len}",
                path.display()
            )));
        }
        if 8_u64.saturating_add(header_len as u64) > file_len {
            return Err(LmTrainError::InvalidInput(format!(
                "tok cache `{}` header extends past EOF",
                path.display()
            )));
        }
        let mut header_bytes = vec![0_u8; header_len];
        file.read_exact(&mut header_bytes)?;
        parse_header_meta_bytes(&header_bytes)
    }

    /// Opens an existing `.tok.safetensors` file via read-only `mmap` and validates all tensor
    /// shapes, dtypes, byte ranges, and `offsets` monotonicity/bounds upfront.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] if the file is missing, truncated, corrupt, or has invalid
    /// offsets.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn open_mmap(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < 8 {
            return Err(LmTrainError::InvalidInput(format!(
                "tok cache `{}` is truncated (< 8 bytes)",
                path.display()
            )));
        }
        let mmap = map_readonly_file(&file)?;
        if mmap.len() < 8 {
            return Err(LmTrainError::InvalidInput(format!(
                "tok cache `{}` mapped size < 8 bytes",
                path.display()
            )));
        }

        let header_len_bytes: [u8; 8] =
            mmap.get(0..8)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    LmTrainError::InvalidInput("missing safetensors header len".to_owned())
                })?;
        let header_len = usize::try_from(u64::from_le_bytes(header_len_bytes)).map_err(|_| {
            LmTrainError::InvalidInput("tok cache header length overflow".to_owned())
        })?;
        if header_len == 0
            || header_len > MAX_HEADER_BYTES
            || 8_usize.saturating_add(header_len) > mmap.len()
        {
            return Err(LmTrainError::InvalidInput(format!(
                "tok cache `{}` has invalid header size {header_len}",
                path.display()
            )));
        }
        let header_slice = mmap
            .get(8..(8 + header_len))
            .ok_or_else(|| LmTrainError::InvalidInput("truncated safetensors header".to_owned()))?;
        let meta = parse_header_meta_bytes(header_slice)?;

        let tensors = SafeTensors::deserialize(&mmap).map_err(|e| {
            LmTrainError::InvalidInput(format!("invalid safetensors `{}`: {e}", path.display()))
        })?;

        let base_ptr = mmap.as_ptr() as usize;
        let data_range_of = |name: &str,
                             expected_dtype: StDtype|
         -> Result<(Range<usize>, usize)> {
            let tv = tensors.tensor(name).map_err(|e| {
                LmTrainError::InvalidInput(format!("tok cache missing tensor `{name}`: {e}"))
            })?;
            if tv.dtype() != expected_dtype {
                return Err(LmTrainError::InvalidInput(format!(
                    "tok cache tensor `{name}` dtype mismatch: expected {expected_dtype:?}, got \
                     {:?}",
                    tv.dtype()
                )));
            }
            if tv.shape().len() != 1 {
                return Err(LmTrainError::InvalidInput(format!(
                    "tok cache tensor `{name}` must be 1-D, got {:?}",
                    tv.shape()
                )));
            }
            let elems = tv.shape()[0];
            let slice = tv.data();
            let elem_bytes = match expected_dtype {
                StDtype::U32 => 4_usize,
                StDtype::U64 => 8_usize,
                _ => 1_usize,
            };
            let expected_bytes = elems.checked_mul(elem_bytes).ok_or_else(|| {
                LmTrainError::InvalidInput(format!("tok cache `{name}` byte length overflow"))
            })?;
            if slice.len() != expected_bytes {
                return Err(LmTrainError::InvalidInput(format!(
                    "tok cache `{name}` byte length mismatch: expected {expected_bytes}, got {}",
                    slice.len()
                )));
            }
            let slice_ptr = slice.as_ptr() as usize;
            let start = slice_ptr.checked_sub(base_ptr).ok_or_else(|| {
                LmTrainError::InvalidInput(format!("tok cache `{name}` pointer out of mmap"))
            })?;
            let end = start.checked_add(slice.len()).ok_or_else(|| {
                LmTrainError::InvalidInput(format!("tok cache `{name}` range overflow"))
            })?;
            if end > mmap.len() {
                return Err(LmTrainError::InvalidInput(format!(
                    "tok cache `{name}` range {start}..{end} exceeds mmap len {}",
                    mmap.len()
                )));
            }
            Ok((start..end, elems))
        };

        let (input_ids_range, total_tokens) = data_range_of("input_ids", StDtype::U32)?;
        let (targets_range, targets_tokens) = data_range_of("targets", StDtype::U32)?;
        let (offsets_range, offsets_len) = data_range_of("offsets", StDtype::U64)?;

        if targets_tokens != total_tokens {
            return Err(LmTrainError::InvalidInput(format!(
                "tok cache targets len ({targets_tokens}) != input_ids len ({total_tokens})"
            )));
        }
        if offsets_len < 2 {
            return Err(LmTrainError::InvalidInput(format!(
                "tok cache offsets must have at least 2 entries, got {offsets_len}"
            )));
        }
        let num_examples = offsets_len - 1;
        if meta.num_examples != num_examples || meta.total_tokens != total_tokens {
            return Err(LmTrainError::InvalidInput(format!(
                "tok cache metadata mismatch: meta=({}, {}), tensors=({num_examples}, \
                 {total_tokens})",
                meta.num_examples, meta.total_tokens
            )));
        }

        // Validate every offset upfront so `get(idx)` is guaranteed safe and panic-free.
        let offsets_bytes = mmap
            .get(offsets_range.clone())
            .ok_or_else(|| LmTrainError::InvalidInput("invalid offsets byte range".to_owned()))?;
        let (offset_chunks, offset_rem) = offsets_bytes.as_chunks::<8>();
        if !offset_rem.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "tok cache offsets byte length not a multiple of 8".to_owned(),
            ));
        }
        let mut prev = 0_u64;
        for (i, &arr) in offset_chunks.iter().enumerate() {
            let off = u64::from_le_bytes(arr);
            if i == 0 && off != 0 {
                return Err(LmTrainError::InvalidInput(format!(
                    "tok cache offsets[0] must be 0, got {off}"
                )));
            }
            if i > 0 && off < prev {
                return Err(LmTrainError::InvalidInput(format!(
                    "tok cache offsets not monotonic at index {i}: {off} < {prev}"
                )));
            }
            if i > 0 && off.saturating_sub(prev) < 2 {
                return Err(LmTrainError::InvalidInput(format!(
                    "tok cache example {} has length < 2",
                    i - 1
                )));
            }
            prev = off;
        }
        if prev != total_tokens as u64 {
            return Err(LmTrainError::InvalidInput(format!(
                "tok cache final offset {prev} != total_tokens {total_tokens}"
            )));
        }

        Ok(Self {
            mmap,
            meta,
            input_ids_range,
            targets_range,
            offsets_range,
            num_examples,
            total_tokens,
        })
    }

    /// Header metadata describing provenance and token length percentiles.
    #[must_use]
    pub const fn meta(&self) -> &TokenizedDatasetMeta {
        &self.meta
    }

    /// Number of tokenized examples stored in this dataset.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.num_examples
    }

    /// Returns `true` if the dataset contains zero examples.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.num_examples == 0
    }

    /// Total token count across all examples.
    #[must_use]
    pub const fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    /// Returns token range `(start, end)` for example `idx` in `O(1)` directly from `mmap`.
    #[must_use]
    pub fn offset_pair(&self, idx: usize) -> Option<(usize, usize)> {
        if idx >= self.num_examples {
            return None;
        }
        let offsets_bytes = self.mmap.get(self.offsets_range.clone())?;
        let base = idx.checked_mul(8)?;
        let s_arr: [u8; 8] = offsets_bytes.get(base..(base + 8))?.try_into().ok()?;
        let e_arr: [u8; 8] = offsets_bytes
            .get((base + 8)..(base + 16))?
            .try_into()
            .ok()?;
        let start = usize::try_from(u64::from_le_bytes(s_arr)).ok()?;
        let end = usize::try_from(u64::from_le_bytes(e_arr)).ok()?;
        if start <= end && end <= self.total_tokens {
            Some((start, end))
        } else {
            None
        }
    }

    /// Returns sequence length of example `idx` in `O(1)`.
    #[must_use]
    pub fn seq_len(&self, idx: usize) -> Option<usize> {
        let (s, e) = self.offset_pair(idx)?;
        Some(e - s)
    }

    /// Reads example `idx` directly from the `mmap` backing in `O(seq_len)`.
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<CausalExample> {
        let (start, end) = self.offset_pair(idx)?;
        let byte_start = start.checked_mul(4)?;
        let byte_end = end.checked_mul(4)?;

        let input_all = self.mmap.get(self.input_ids_range.clone())?;
        let target_all = self.mmap.get(self.targets_range.clone())?;
        let input_slice = input_all.get(byte_start..byte_end)?;
        let target_slice = target_all.get(byte_start..byte_end)?;

        let len = end - start;
        let mut input_ids = Vec::with_capacity(len);
        let mut targets = Vec::with_capacity(len);
        for &arr in input_slice.as_chunks::<4>().0 {
            input_ids.push(u32::from_le_bytes(arr));
        }
        for &arr in target_slice.as_chunks::<4>().0 {
            targets.push(u32::from_le_bytes(arr));
        }
        Some(CausalExample { input_ids, targets })
    }

    /// Materializes every example into a `Vec<CausalExample>`.
    #[must_use]
    pub fn all_examples(&self) -> Vec<CausalExample> {
        (0..self.num_examples).filter_map(|i| self.get(i)).collect()
    }
}

/// Zero-copy random-access view over an SFT dataset (implemented by both `mmap`-backed
/// [`TokenizedDataset`] and in-memory slices `&[CausalExample]`), allowing training loops to
/// stream only the active mini-batch into RAM rather than materializing the entire corpus.
pub trait SftDataset {
    /// Total number of examples in the dataset.
    fn len(&self) -> usize;

    /// Returns `true` if the dataset contains zero examples.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns token sequence length of example `idx` in `O(1)`.
    fn seq_len(&self, idx: usize) -> Option<usize>;

    /// Loads example `idx` on demand (zero-copy slice decode for `mmap`).
    fn get_example(&self, idx: usize) -> Option<CausalExample>;
}

impl SftDataset for TokenizedDataset {
    fn len(&self) -> usize {
        self.num_examples
    }

    fn seq_len(&self, idx: usize) -> Option<usize> {
        Self::seq_len(self, idx)
    }

    fn get_example(&self, idx: usize) -> Option<CausalExample> {
        self.get(idx)
    }
}

impl SftDataset for [CausalExample] {
    fn len(&self) -> usize {
        <[CausalExample]>::len(self)
    }

    fn seq_len(&self, idx: usize) -> Option<usize> {
        self.get(idx).map(CausalExample::seq_len)
    }

    fn get_example(&self, idx: usize) -> Option<CausalExample> {
        self.get(idx).cloned()
    }
}

impl SftDataset for Vec<CausalExample> {
    fn len(&self) -> usize {
        Self::len(self)
    }

    fn seq_len(&self, idx: usize) -> Option<usize> {
        self.get(idx).map(CausalExample::seq_len)
    }

    fn get_example(&self, idx: usize) -> Option<CausalExample> {
        self.get(idx).cloned()
    }
}

fn parse_header_meta_bytes(header_bytes: &[u8]) -> Result<TokenizedDatasetMeta> {
    let val: serde_json::Value = serde_json::from_slice(header_bytes)
        .map_err(|e| LmTrainError::InvalidInput(format!("invalid safetensors header JSON: {e}")))?;
    let meta_obj = val
        .get("__metadata__")
        .and_then(|v| v.as_object())
        .ok_or_else(|| {
            LmTrainError::InvalidInput("tok cache missing `__metadata__` header object".to_owned())
        })?;
    let mut map = HashMap::with_capacity(meta_obj.len());
    for (k, v) in meta_obj {
        if let Some(s) = v.as_str() {
            map.insert(k.clone(), s.to_owned());
        }
    }
    TokenizedDatasetMeta::from_header_map(&map)
}

fn percentile_sorted(sorted: &[usize], pct: usize) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1).saturating_mul(pct)) / 100;
    sorted.get(idx).copied().unwrap_or(0)
}

/// Computes a fast deterministic BLAKE3 fingerprint for a dataset file or directory.
///
/// Files `<= 16 MiB` are hashed in full; larger files hash their byte length plus the first and
/// last `256 KiB` blocks so multi-gigabyte Parquet shards fingerprint in milliseconds.
///
/// # Errors
///
/// Propagates filesystem I/O errors.
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn compute_source_fingerprint(path: &Path) -> Result<String> {
    let meta = fs::metadata(path)?;
    let mut hasher = blake3::Hasher::new();
    if meta.is_dir() {
        hasher.update(b"dir:");
        let mut entries: Vec<PathBuf> = fs::read_dir(path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        entries.sort();
        for entry in entries {
            let name = entry
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            hasher.update(name.as_bytes());
            hasher.update(b"\0");
            hash_file_into(&entry, &mut hasher)?;
        }
    } else {
        hasher.update(b"file:");
        hash_file_into(path, &mut hasher)?;
    }
    Ok(hasher.finalize().to_hex().to_string())
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn hash_file_into(path: &Path, hasher: &mut blake3::Hasher) -> Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    hasher.update(&len.to_le_bytes());
    if len <= FULL_HASH_THRESHOLD_BYTES {
        let mut buf = vec![0_u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            if let Some(chunk) = buf.get(..n) {
                hasher.update(chunk);
            }
        }
    } else {
        let mut buf = vec![0_u8; SAMPLE_HASH_BYTES];
        let n_head = file.read(&mut buf)?;
        if let Some(chunk) = buf.get(..n_head) {
            hasher.update(chunk);
        }
        let tail_start = len.saturating_sub(SAMPLE_HASH_BYTES as u64);
        file.seek(SeekFrom::Start(tail_start))?;
        let n_tail = file.read(&mut buf)?;
        if let Some(chunk) = buf.get(..n_tail) {
            hasher.update(chunk);
        }
    }
    Ok(())
}

/// Computes a deterministic BLAKE3 fingerprint of a model directory's tokenizer and chat template
/// files (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`).
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn compute_tokenizer_fingerprint(model_dir: &Path) -> String {
    let mut hasher = blake3::Hasher::new();
    for name in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ] {
        let p = model_dir.join(name);
        if let Ok(bytes) = fs::read(&p) {
            hasher.update(name.as_bytes());
            hasher.update(b":");
            hasher.update(&bytes);
        }
    }
    hasher.finalize().to_hex().to_string()
}

/// Default on-disk cache directory for auto-generated `*.tok.safetensors` files
/// (`$HOME/.cache/tensa/tok-cache`).
#[must_use]
pub fn default_tok_cache_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".cache")
            .join("tensa")
            .join("tok-cache");
    }
    std::env::temp_dir().join("tensa-tok-cache")
}

/// Loads `source_path` via `mmap` cache if an up-to-date `.tok.safetensors` cache entry exists, or
/// tokenizes `source_path`, writes it atomically into `cache_dir`, and returns the `mmap`-opened
/// [`TokenizedDataset`] alongside `(cache_path, was_cache_hit)`.
///
/// If `source_path` is already a `.tok.safetensors` archive, opens it directly with zero copying.
///
/// # Errors
///
/// Returns [`LmTrainError`] on tokenization, cache read/write, or validation failures.
#[allow(clippy::too_many_arguments)]
pub fn load_or_build_tokenized_dataset(
    source_path: &Path,
    cache_dir: &Path,
    tokenizer: &Tokenizer,
    tokenizer_blake3: &str,
    template: &ChatTemplate,
    template_blake3: &str,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<(TokenizedDataset, PathBuf, bool)> {
    if is_tok_safetensors_path(source_path) {
        let ds = TokenizedDataset::open_mmap(source_path)?;
        return Ok((ds, source_path.to_path_buf(), true));
    }

    let effective_template_blake3 = if let Some(sys) = template.system_prompt() {
        let mut h = blake3::Hasher::new();
        h.update(template_blake3.as_bytes());
        h.update(b"|sys:");
        h.update(sys.as_bytes());
        h.finalize().to_hex().to_string()
    } else {
        template_blake3.to_owned()
    };

    let source_blake3 = compute_source_fingerprint(source_path)?;
    let mut key_hasher = blake3::Hasher::new();
    key_hasher.update(TOK_CACHE_FORMAT_VERSION.as_bytes());
    key_hasher.update(b"|");
    key_hasher.update(TOKENIZATION_LOGIC_VERSION.as_bytes());
    key_hasher.update(b"|");
    key_hasher.update(source_blake3.as_bytes());
    key_hasher.update(b"|");
    key_hasher.update(tokenizer_blake3.as_bytes());
    key_hasher.update(b"|");
    key_hasher.update(effective_template_blake3.as_bytes());
    key_hasher.update(b"|");
    key_hasher.update(max_seq_len.to_string().as_bytes());
    if let Some(eos) = eos_token_id {
        key_hasher.update(b"|");
        key_hasher.update(eos.to_string().as_bytes());
    }
    let key_hex = key_hasher.finalize().to_hex().to_string();
    let short_key = key_hex.get(..24).unwrap_or(&key_hex);
    let cache_path = cache_dir.join(format!("{short_key}.tok.safetensors"));

    if cache_path.is_file()
        && let Ok(meta) = TokenizedDataset::read_header_meta(&cache_path)
        && meta.source_blake3 == source_blake3
        && meta.tokenizer_blake3 == tokenizer_blake3
        && meta.template_blake3 == effective_template_blake3
        && meta.max_seq_len == max_seq_len
        && let Ok(ds) = TokenizedDataset::open_mmap(&cache_path)
    {
        return Ok((ds, cache_path, true));
    }

    let examples = load_sft_dataset(source_path, tokenizer, template, eos_token_id, max_seq_len)?;
    TokenizedDataset::write_atomic(
        &cache_path,
        &examples,
        &source_blake3,
        tokenizer_blake3,
        &effective_template_blake3,
        max_seq_len,
    )?;
    let ds = TokenizedDataset::open_mmap(&cache_path)?;
    Ok((ds, cache_path, false))
}

/// Tokenizes `source_path` using only the tokenizer, chat template, and `config.json` from
/// `model_dir` (zero GPU allocation, zero model weight loading) and writes a portable
/// `*.tok.safetensors` archive atomically to `out_path`.
///
/// # Errors
///
/// Returns [`LmTrainError`] if the tokenizer, config, or source dataset cannot be read or written.
pub fn pack_sft_dataset_from_model_dir(
    source_path: &Path,
    model_dir: &Path,
    out_path: &Path,
    max_seq_len: usize,
) -> Result<TokenizedDatasetMeta> {
    let tok_path = model_dir.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
        LmTrainError::Tokenizer(format!("failed loading `{}`: {e}", tok_path.display()))
    })?;
    let template = ChatTemplate::load_from_dir(model_dir);
    let eos = crate::config::CausalLmConfig::from_file(&model_dir.join("config.json"))
        .ok()
        .and_then(|c| c.eos_token_ids.first().copied());
    let source_blake3 = compute_source_fingerprint(source_path)?;
    let tok_blake3 = compute_tokenizer_fingerprint(model_dir);
    let examples = load_sft_dataset(source_path, &tokenizer, &template, eos, max_seq_len)?;
    TokenizedDataset::write_atomic(
        out_path,
        &examples,
        &source_blake3,
        &tok_blake3,
        &tok_blake3,
        max_seq_len,
    )
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use tensa_ops::CCE_IGNORE_INDEX;

    use super::*;

    fn sample_examples() -> Vec<CausalExample> {
        vec![
            CausalExample::from_prompt_completion(&[1, 2], &[3, 4, 5], 64).unwrap(),
            CausalExample::from_prompt_completion(&[10, 20, 30], &[40, 50], 64).unwrap(),
            CausalExample::from_prompt_completion(&[7], &[8, 9, 10, 11, 12, 13], 64).unwrap(),
        ]
    }

    #[test]
    fn test_should_roundtrip_tok_safetensors_via_mmap_and_header_only_meta() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("train.tok.safetensors");
        let examples = sample_examples();

        let written = TokenizedDataset::write_atomic(
            &path, &examples, "src_hash", "tok_hash", "tpl_hash", 512,
        )
        .unwrap();

        assert_eq!(written.num_examples, 3);
        assert_eq!(written.total_tokens, 5 + 5 + 7);
        assert_eq!(written.p50_len, 5);
        assert_eq!(written.max_len, 7);

        let header_meta = TokenizedDataset::read_header_meta(&path).unwrap();
        assert_eq!(header_meta, written);

        let mapped = TokenizedDataset::open_mmap(&path).unwrap();
        assert_eq!(mapped.len(), 3);
        assert_eq!(mapped.total_tokens(), 17);
        assert_eq!(mapped.seq_len(0), Some(5));
        assert_eq!(mapped.seq_len(2), Some(7));
        assert_eq!(mapped.seq_len(3), None);
        assert_eq!(mapped.all_examples(), examples);
        assert_eq!(mapped.get(0).unwrap().targets[0], CCE_IGNORE_INDEX);
        assert_eq!(mapped.get(0).unwrap().targets[1], 3);
    }

    #[test]
    fn test_should_reject_corrupt_or_non_monotonic_offsets_in_tok_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.tok.safetensors");

        let input_bytes = [1_u32, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let target_bytes = input_bytes.clone();
        // Non-monotonic offsets: [0, 3, 2]
        let bad_offsets = [0_u64, 3, 2]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();

        let meta = TokenizedDatasetMeta {
            format_version: TOK_CACHE_FORMAT_VERSION.to_owned(),
            source_blake3: "s".to_owned(),
            tokenizer_blake3: "t".to_owned(),
            template_blake3: "p".to_owned(),
            max_seq_len: 64,
            num_examples: 2,
            total_tokens: 4,
            total_supervised_tokens: 2,
            p50_len: 2,
            p95_len: 2,
            max_len: 2,
        };
        let bytes = safetensors::serialize(
            [
                (
                    "input_ids",
                    TensorView::new(StDtype::U32, vec![4], &input_bytes).unwrap(),
                ),
                (
                    "targets",
                    TensorView::new(StDtype::U32, vec![4], &target_bytes).unwrap(),
                ),
                (
                    "offsets",
                    TensorView::new(StDtype::U64, vec![3], &bad_offsets).unwrap(),
                ),
            ],
            Some(meta.to_header_map()),
        )
        .unwrap();
        fs::write(&path, bytes).unwrap();

        let err = TokenizedDataset::open_mmap(&path).unwrap_err();
        assert!(
            matches!(err, LmTrainError::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_should_cache_hit_and_invalidate_on_source_change() {
        use tokenizers::{models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};

        let vocab = ["<unk>", "hello", "world", "fix", "bug", "done"]
            .iter()
            .enumerate()
            .map(|(i, s)| ((*s).to_owned(), i as u32))
            .collect();
        let mut tok = Tokenizer::new(
            WordLevel::builder()
                .vocab(vocab)
                .unk_token("<unk>".to_owned())
                .build()
                .unwrap(),
        );
        tok.with_pre_tokenizer(Some(Whitespace {}));

        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("data.jsonl");
        let cache_dir = dir.path().join("cache");
        fs::write(
            &src,
            "{\"prompt\":\"hello\",\"completion\":\"world done\"}\n",
        )
        .unwrap();

        let tpl = ChatTemplate::fallback_chatml();
        let (ds1, p1, hit1) =
            load_or_build_tokenized_dataset(&src, &cache_dir, &tok, "tok1", &tpl, "tpl1", None, 64)
                .unwrap();
        assert!(!hit1);
        assert_eq!(ds1.len(), 1);
        assert!(p1.is_file());

        // Second call with identical inputs -> instant mmap cache hit.
        let (ds2, p2, hit2) =
            load_or_build_tokenized_dataset(&src, &cache_dir, &tok, "tok1", &tpl, "tpl1", None, 64)
                .unwrap();
        assert!(hit2);
        assert_eq!(p1, p2);
        assert_eq!(ds2.all_examples(), ds1.all_examples());

        // Mutating source invalidates cache and produces a fresh file.
        fs::write(
            &src,
            "{\"prompt\":\"hello\",\"completion\":\"world \
             done\"}\n{\"prompt\":\"fix\",\"completion\":\"bug done\"}\n",
        )
        .unwrap();
        let (ds3, p3, hit3) =
            load_or_build_tokenized_dataset(&src, &cache_dir, &tok, "tok1", &tpl, "tpl1", None, 64)
                .unwrap();
        assert!(!hit3);
        assert_ne!(p3, p1);
        assert_eq!(ds3.len(), 2);
    }
}
