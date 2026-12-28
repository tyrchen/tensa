//! Streaming [`IterableDataset`] contract and pure-Rust zero-`unsafe` [`WebDataset`] POSIX/PAX/GNU
//! tar shard reader (`clade:DES-545` §4.5, `clade:PLAN-125` PR-7.1).
//!
//! Groups consecutive tar archive members sharing the same sample stem (e.g. `00001.jpg`,
//! `00001.txt`, `00001.json`) into a single [`WebDatasetSample`] without unpacking to disk,
//! supporting USTAR `prefix`, PAX extended headers (`typeflag == b'x'`), GNU LongLink (`b'L'`),
//! header checksum verification, entry size bounds, and exact per-sample [`StreamCursor`]s.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::error::{DataError, Result};

/// Maximum single tar entry payload allowed in a WebDataset shard (256 MiB OOM guard).
const MAX_TAR_ENTRY_BYTES: usize = 256 * 1024 * 1024;
/// Maximum file size representable in an 11-digit octal POSIX tar size field (`8 GiB - 1`).
const MAX_POSIX_OCTAL_SIZE: usize = 0o777_7777_7777;

/// Serializable cursor for resuming an [`IterableDataset`] mid-stream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StreamCursor {
    /// Current shard index (`0`-based).
    pub shard_index: usize,
    /// Number of samples already yielded within the current shard.
    pub sample_in_shard: usize,
    /// Total samples yielded across all shards so far.
    pub total_samples: u64,
}

/// Streaming dataset contract (`torch.utils.data.IterableDataset`) for datasets too large for
/// random-access indexing (multi-terabyte WebDataset shards, network streams).
pub trait IterableDataset: Send + Sync {
    /// Sample item yielded by the stream.
    type Item: Send;

    /// Opens a fresh iterator starting at `cursor`.
    ///
    /// # Errors
    /// Propagates shard open or seek errors.
    fn iter_from(
        &self,
        cursor: StreamCursor,
    ) -> Result<Box<dyn Iterator<Item = Result<Self::Item>> + Send>>;

    /// Opens a fresh iterator starting from the beginning.
    ///
    /// # Errors
    /// Propagates shard open errors.
    fn iter(&self) -> Result<Box<dyn Iterator<Item = Result<Self::Item>> + Send>> {
        self.iter_from(StreamCursor::default())
    }
}

/// One grouped multimodal sample decoded from a WebDataset `.tar` shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebDatasetSample {
    /// Sample key / stem (e.g. `"000042"` or `"subdir/000042"`).
    pub key: String,
    /// Map from extension (without leading dot, e.g. `"txt"`, `"json"`, `"wav"`, `"png"`) to raw
    /// entry bytes.
    pub fields: BTreeMap<String, Vec<u8>>,
    /// Exact resumable [`StreamCursor`] positioned immediately *after* this sample so callers can
    /// persist it and pass it directly to [`IterableDataset::iter_from`].
    pub cursor: StreamCursor,
}

impl WebDatasetSample {
    /// Reads field `ext` as UTF-8 text if present.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidData`] if bytes are not valid UTF-8.
    pub fn field_str(&self, ext: &str) -> Result<Option<&str>> {
        let Some(bytes) = self.fields.get(ext) else {
            return Ok(None);
        };
        let s = std::str::from_utf8(bytes)
            .map_err(|e| DataError::InvalidData(format!("field '{ext}' invalid utf8: {e}")))?;
        Ok(Some(s))
    }
}

/// Streaming WebDataset `.tar` shard reader implementing [`IterableDataset`].
#[derive(Debug, Clone)]
pub struct WebDataset {
    shards: Vec<PathBuf>,
}

impl WebDataset {
    /// Creates a [`WebDataset`] over an ordered list of `.tar` shard paths.
    #[must_use]
    pub const fn new(shards: Vec<PathBuf>) -> Self {
        Self { shards }
    }

    /// Configured shard paths.
    #[must_use]
    pub fn shards(&self) -> &[PathBuf] {
        &self.shards
    }
}

fn split_stem_ext(raw_name: &str) -> Option<(String, String)> {
    let trimmed = raw_name.trim_start_matches("./").trim();
    if trimmed.is_empty() || trimmed.ends_with('/') {
        return None;
    }
    let (dir, base) = match trimmed.rsplit_once('/') {
        Some((d, b)) => (Some(d), b),
        None => (None, trimmed),
    };
    let dot = base.find('.')?;
    let stem = &base[..dot];
    let ext = &base[dot + 1..];
    if stem.is_empty() || ext.is_empty() {
        return None;
    }
    let key = match dir {
        Some(d) if !d.is_empty() => format!("{d}/{stem}"),
        _ => stem.to_owned(),
    };
    Some((key, ext.to_owned()))
}

fn parse_octal_size(field: &[u8]) -> Result<usize> {
    if !field.is_empty() && (field[0] & 0x80) != 0 {
        let mut val = 0_u64;
        for &b in &field[1..] {
            val = (val << 8) | u64::from(b);
        }
        return usize::try_from(val)
            .map_err(|_| DataError::InvalidData("tar entry size overflows usize".to_owned()));
    }
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let s = std::str::from_utf8(&field[..end])
        .map_err(|e| DataError::InvalidData(format!("tar octal field invalid utf8: {e}")))?
        .trim();
    if s.is_empty() {
        return Ok(0);
    }
    usize::from_str_radix(s, 8)
        .map_err(|e| DataError::InvalidData(format!("invalid tar octal size '{s}': {e}")))
}

fn verify_tar_checksum(header: &[u8; 512]) -> Result<()> {
    let stored = parse_octal_size(&header[148..156])?;
    let mut unsigned_sum: usize = 0;
    let mut signed_sum: isize = 0;
    for (i, &b) in header.iter().enumerate() {
        let byte = if (148..156).contains(&i) { b' ' } else { b };
        unsigned_sum += usize::from(byte);
        signed_sum += isize::from(byte as i8);
    }
    if stored == unsigned_sum || (signed_sum >= 0 && stored == signed_sum as usize) {
        Ok(())
    } else {
        Err(DataError::InvalidData(format!(
            "tar header checksum mismatch: stored={stored} computed={unsigned_sum}"
        )))
    }
}

fn cstr_field(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn parse_pax_records(data: &[u8]) -> (Option<String>, Option<usize>) {
    let mut path_override = None;
    let mut size_override = None;
    let mut pos = 0;
    while pos < data.len() {
        let Some(sp_rel) = data[pos..].iter().position(|&b| b == b' ') else {
            break;
        };
        let Ok(len_str) = std::str::from_utf8(&data[pos..pos + sp_rel]) else {
            break;
        };
        let Ok(rec_len) = len_str.parse::<usize>() else {
            break;
        };
        if rec_len == 0 || pos + rec_len > data.len() {
            break;
        }
        let body = &data[pos + sp_rel + 1..pos + rec_len];
        let body = body.strip_suffix(b"\n").unwrap_or(body);
        if let Some(eq) = body.iter().position(|&b| b == b'=') {
            let k = &body[..eq];
            let v = &body[eq + 1..];
            if k == b"path"
                && let Ok(s) = std::str::from_utf8(v)
            {
                path_override = Some(s.to_owned());
            } else if k == b"size"
                && let Ok(s) = std::str::from_utf8(v)
                && let Ok(sz) = s.parse::<usize>()
            {
                size_override = Some(sz);
            }
        }
        pos += rec_len;
    }
    (path_override, size_override)
}

#[allow(clippy::disallowed_types)]
fn read_exact_or_eof(reader: &mut BufReader<File>, buf: &mut [u8]) -> Result<bool> {
    let mut read_total = 0;
    while read_total < buf.len() {
        match reader.read(&mut buf[read_total..]) {
            Ok(0) => {
                if read_total == 0 {
                    return Ok(false);
                }
                return Err(DataError::InvalidData(
                    "unexpected EOF inside tar block".to_owned(),
                ));
            }
            Ok(n) => read_total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(DataError::Io(e)),
        }
    }
    Ok(true)
}

#[allow(clippy::disallowed_types)]
fn read_tar_payload(reader: &mut BufReader<File>, size: usize) -> Result<Vec<u8>> {
    if size > MAX_TAR_ENTRY_BYTES {
        return Err(DataError::InvalidData(format!(
            "tar entry size {size} exceeds maximum allowed {MAX_TAR_ENTRY_BYTES} bytes"
        )));
    }
    let mut data = vec![0_u8; size];
    if size > 0 {
        reader.read_exact(&mut data)?;
        let pad = (512 - (size % 512)) % 512;
        if pad > 0 {
            let mut skip = [0_u8; 512];
            reader.read_exact(&mut skip[..pad])?;
        }
    }
    Ok(data)
}

#[allow(clippy::disallowed_types)]
fn read_next_regular_tar_entry(reader: &mut BufReader<File>) -> Result<Option<(String, Vec<u8>)>> {
    let mut pax_path: Option<String> = None;
    let mut pax_size: Option<usize> = None;
    let mut gnu_long_name: Option<String> = None;

    loop {
        let mut header = [0_u8; 512];
        if !read_exact_or_eof(reader, &mut header)? {
            return Ok(None);
        }
        if header.iter().all(|&b| b == 0) {
            return Ok(None);
        }
        verify_tar_checksum(&header)?;

        let typeflag = header[156];
        let raw_size = parse_octal_size(&header[124..136])?;
        let size = pax_size.take().unwrap_or(raw_size);

        match typeflag {
            b'x' => {
                let payload = read_tar_payload(reader, raw_size)?;
                let (p, s) = parse_pax_records(&payload);
                pax_path = p;
                pax_size = s;
                continue;
            }
            b'L' => {
                let payload = read_tar_payload(reader, raw_size)?;
                let end = payload
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(payload.len());
                gnu_long_name = Some(String::from_utf8_lossy(&payload[..end]).into_owned());
                continue;
            }
            b'0' | 0 => {
                let data = read_tar_payload(reader, size)?;
                let name = if let Some(p) = pax_path.take() {
                    p
                } else if let Some(g) = gnu_long_name.take() {
                    g
                } else {
                    let base = cstr_field(&header[..100]);
                    let prefix = cstr_field(&header[345..500]);
                    if prefix.is_empty() {
                        base
                    } else {
                        format!("{prefix}/{base}")
                    }
                };
                return Ok(Some((name, data)));
            }
            _ => {
                // Skip directories (`b'5'`), symlinks (`b'2'`), global PAX headers (`b'g'`), etc.
                pax_path = None;
                gnu_long_name = None;
                let _ = read_tar_payload(reader, size)?;
            }
        }
    }
}

#[allow(clippy::disallowed_types)]
struct WebDatasetIter {
    shards: Vec<PathBuf>,
    shard_idx: usize,
    reader: Option<BufReader<File>>,
    pending_key: Option<String>,
    pending_fields: BTreeMap<String, Vec<u8>>,
    skip_in_first_shard: usize,
    sample_in_shard: usize,
    total_samples: u64,
}

impl WebDatasetIter {
    #[allow(clippy::disallowed_types)]
    fn open_current_shard(&mut self) -> Result<bool> {
        if self.shard_idx < self.shards.len() {
            let file = File::open(&self.shards[self.shard_idx])?;
            self.reader = Some(BufReader::new(file));
            return Ok(true);
        }
        Ok(false)
    }

    fn emit_sample(
        &mut self,
        key: String,
        fields: BTreeMap<String, Vec<u8>>,
    ) -> Option<WebDatasetSample> {
        self.sample_in_shard += 1;
        if self.skip_in_first_shard > 0 {
            self.skip_in_first_shard -= 1;
            return None;
        }
        self.total_samples += 1;
        Some(WebDatasetSample {
            key,
            fields,
            cursor: StreamCursor {
                shard_index: self.shard_idx,
                sample_in_shard: self.sample_in_shard,
                total_samples: self.total_samples,
            },
        })
    }
}

impl Iterator for WebDatasetIter {
    type Item = Result<WebDatasetSample>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.reader.is_none() {
                match self.open_current_shard() {
                    Ok(true) => {}
                    Ok(false) => return None,
                    Err(e) => {
                        self.shard_idx = self.shards.len();
                        return Some(Err(e));
                    }
                }
            }
            let reader = self.reader.as_mut()?;
            match read_next_regular_tar_entry(reader) {
                Ok(Some((name, data))) => {
                    let Some((stem, ext)) = split_stem_ext(&name) else {
                        continue;
                    };
                    match self.pending_key.as_deref() {
                        Some(cur) if cur == stem => {
                            self.pending_fields.insert(ext, data);
                        }
                        Some(_) => {
                            let Some(done_key) = self.pending_key.replace(stem) else {
                                continue;
                            };
                            let done_fields = std::mem::take(&mut self.pending_fields);
                            self.pending_fields.insert(ext, data);
                            if let Some(sample) = self.emit_sample(done_key, done_fields) {
                                return Some(Ok(sample));
                            }
                        }
                        None => {
                            self.pending_key = Some(stem);
                            self.pending_fields.insert(ext, data);
                        }
                    }
                }
                Ok(None) => {
                    self.reader = None;
                    let completed = self.pending_key.take().map(|k| {
                        let f = std::mem::take(&mut self.pending_fields);
                        (k, f)
                    });
                    if let Some((done_key, done_fields)) = completed {
                        let sample_opt = self.emit_sample(done_key, done_fields);
                        // Advance shard boundary AFTER stamping cursor on the final sample
                        // (or immediately if skipped).
                        self.shard_idx += 1;
                        self.sample_in_shard = 0;
                        if let Some(mut sample) = sample_opt {
                            // Position cursor at start of next shard so resume does not re-open
                            // the finished shard unnecessarily.
                            sample.cursor = StreamCursor {
                                shard_index: self.shard_idx,
                                sample_in_shard: 0,
                                total_samples: self.total_samples,
                            };
                            return Some(Ok(sample));
                        }
                    } else {
                        self.shard_idx += 1;
                        self.sample_in_shard = 0;
                    }
                }
                Err(e) => {
                    self.reader = None;
                    self.shard_idx = self.shards.len();
                    return Some(Err(e));
                }
            }
        }
    }
}

impl IterableDataset for WebDataset {
    type Item = WebDatasetSample;

    fn iter_from(
        &self,
        cursor: StreamCursor,
    ) -> Result<Box<dyn Iterator<Item = Result<Self::Item>> + Send>> {
        if cursor.shard_index > self.shards.len() {
            return Err(DataError::InvalidData(format!(
                "shard_index {} out of bounds (shards={})",
                cursor.shard_index,
                self.shards.len()
            )));
        }
        Ok(Box::new(WebDatasetIter {
            shards: self.shards.clone(),
            shard_idx: cursor.shard_index,
            reader: None,
            pending_key: None,
            pending_fields: BTreeMap::new(),
            skip_in_first_shard: cursor.sample_in_shard,
            sample_in_shard: 0,
            total_samples: cursor.total_samples,
        }))
    }
}

/// Writes a valid POSIX USTAR `.tar` archive from `(name, bytes)` entries (useful for dataset
/// sharding pipelines and zero-network unit/integration tests).
///
/// # Errors
/// Propagates I/O or oversized entry name/payload errors.
#[allow(clippy::disallowed_types)]
pub fn write_webdataset_tar(path: &Path, entries: &[(&str, &[u8])]) -> Result<()> {
    use std::io::Write;
    let mut file = File::create(path)?;
    for &(name, data) in entries {
        if name.len() > 100 {
            return Err(DataError::InvalidData(format!(
                "tar entry name '{name}' exceeds 100-byte POSIX header limit"
            )));
        }
        if data.len() > MAX_POSIX_OCTAL_SIZE {
            return Err(DataError::InvalidData(format!(
                "tar entry '{name}' size {} exceeds 8 GiB POSIX octal limit",
                data.len()
            )));
        }
        let mut header = [0_u8; 512];
        header[..name.len()].copy_from_slice(name.as_bytes());
        header[100..108].copy_from_slice(b"0000644\0");
        header[108..116].copy_from_slice(b"0000000\0");
        header[116..124].copy_from_slice(b"0000000\0");
        let size_oct = format!("{:011o}\0", data.len());
        header[124..136].copy_from_slice(size_oct.as_bytes());
        header[136..148].copy_from_slice(b"00000000000\0");
        header[148..156].fill(b' ');
        header[156] = b'0';
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        let chksum: u32 = header.iter().map(|&b| u32::from(b)).sum();
        let chk_oct = format!("{chksum:06o}\0 ");
        header[148..156].copy_from_slice(chk_oct.as_bytes());
        file.write_all(&header)?;
        file.write_all(data)?;
        let pad = (512 - (data.len() % 512)) % 512;
        if pad > 0 {
            let zeros = [0_u8; 512];
            file.write_all(&zeros[..pad])?;
        }
    }
    let eof = [0_u8; 1024];
    file.write_all(&eof)?;
    file.flush()?;
    Ok(())
}
