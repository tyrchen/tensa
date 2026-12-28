//! Core [`Dataset`] trait and built-in multimodal datasets ([`InMemoryDataset`], positional-`pread`
//! [`JsonlDataset`], [`ImageDataset`], [`WavAudioDataset`], [`SymphoniaAudioDataset`], and
//! [`ParquetRowDataset`]) (`clade:DES-497` M3-PR2, `clade:PLAN-125` PR-7.1).
#![forbid(unsafe_code)]

#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::Arc,
};

use parquet::{
    file::reader::{FileReader, SerializedFileReader},
    record::Field,
};
use rayon::prelude::*;
use serde::de::DeserializeOwned;
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error as SymphoniaError,
    formats::FormatOptions, io::MediaSourceStream, meta::MetadataOptions, probe::Hint,
};

use crate::error::{DataError, Result};

/// Indexed random-access dataset contract (`torch.utils.data.Dataset`).
pub trait Dataset: Send + Sync {
    /// Sample item produced per index.
    type Item: Send;

    /// Total number of records in the dataset.
    fn len(&self) -> usize;

    /// Returns `true` when the dataset contains zero items.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Loads and returns the sample at `index`.
    ///
    /// # Errors
    /// Returns [`DataError`] on out-of-bounds index or decode/I/O failure.
    fn get(&self, index: usize) -> Result<Self::Item>;
}

/// Simple in-memory vector-backed dataset.
#[derive(Debug, Clone)]
pub struct InMemoryDataset<T> {
    items: Vec<T>,
}

impl<T> InMemoryDataset<T> {
    /// Wraps an existing `Vec<T>` as a [`Dataset`].
    #[must_use]
    pub const fn new(items: Vec<T>) -> Self {
        Self { items }
    }
}

impl<T: Clone + Send + Sync> Dataset for InMemoryDataset<T> {
    type Item = T;

    fn len(&self) -> usize {
        self.items.len()
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        self.items.get(index).cloned().ok_or_else(|| {
            DataError::InvalidData(format!(
                "index {index} out of range (len={})",
                self.items.len()
            ))
        })
    }
}

/// O(1) random-access byte-offset indexed JSONL dataset backed by a shared file descriptor and
/// lock-free positional `pread` (`FileExt::read_exact_at`) on Unix — zero per-sample `File::open`
/// syscalls and never loads the full file into RAM (`clade:PLAN-125` PR-7.1).
#[allow(clippy::disallowed_types)]
#[derive(Debug)]
pub struct JsonlDataset<T> {
    #[cfg(any(unix, windows))]
    file: Arc<File>,
    #[cfg(not(any(unix, windows)))]
    file: Arc<std::sync::Mutex<File>>,
    /// `(byte_offset, byte_len)` of each non-empty line.
    spans: Vec<(u64, usize)>,
    _marker: std::marker::PhantomData<fn() -> T>,
}

impl<T: DeserializeOwned + Send + Sync> JsonlDataset<T> {
    /// Scans line byte spans once (validating UTF-8) so arbitrary shuffled indices read in O(1)
    /// positional `pread` time across worker threads with zero mutex contention.
    ///
    /// # Errors
    /// Propagates filesystem I/O or UTF-8 validation errors.
    #[allow(clippy::disallowed_types)]
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let scan_file = File::open(path.as_ref())?;
        let mut reader = BufReader::new(scan_file);
        let mut spans = Vec::new();
        let mut line = String::new();
        let mut pos = 0_u64;
        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            if !line.trim().is_empty() {
                spans.push((pos, n));
            }
            pos = pos.saturating_add(n as u64);
        }
        // Reuse the exact opened file descriptor to avoid path-replacement TOCTOU.
        let inner = reader.into_inner();
        #[cfg(any(unix, windows))]
        let file = Arc::new(inner);
        #[cfg(not(any(unix, windows)))]
        let file = Arc::new(std::sync::Mutex::new(inner));
        Ok(Self {
            file,
            spans,
            _marker: std::marker::PhantomData,
        })
    }
}

impl<T: DeserializeOwned + Send + Sync> Dataset for JsonlDataset<T> {
    type Item = T;

    fn len(&self) -> usize {
        self.spans.len()
    }

    #[allow(clippy::disallowed_types)]
    fn get(&self, index: usize) -> Result<Self::Item> {
        let &(off, len) = self.spans.get(index).ok_or_else(|| {
            DataError::InvalidData(format!(
                "jsonl index {index} out of range (len={})",
                self.spans.len()
            ))
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if self.file.metadata()?.nlink() == 0 {
                return Err(DataError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "jsonl backing file was unlinked after open",
                )));
            }
        }
        let mut buf = vec![0_u8; len];
        let mut got = 0_usize;
        #[cfg(unix)]
        {
            while got < len {
                match self.file.read_at(&mut buf[got..], off + (got as u64)) {
                    Ok(0) => break,
                    Ok(n) => got += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(DataError::Io(e)),
                }
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            while got < len {
                match self.file.seek_read(&mut buf[got..], off + (got as u64)) {
                    Ok(0) => break,
                    Ok(n) => got += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(DataError::Io(e)),
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let mut f = self
                .file
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            f.seek(SeekFrom::Start(off))?;
            while got < len {
                match f.read(&mut buf[got..]) {
                    Ok(0) => break,
                    Ok(n) => got += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(DataError::Io(e)),
                }
            }
        }
        buf.truncate(got);
        let text = std::str::from_utf8(&buf)
            .map_err(|e| DataError::InvalidData(format!("jsonl line invalid utf8: {e}")))?;
        Ok(serde_json::from_str(text.trim())?)
    }
}

/// Decoded CHW RGB image sample (`[3, H, W]` in `[0.0, 1.0]`).
#[derive(Debug, Clone)]
pub struct ImageSample {
    /// Flattened CHW float pixels `[3 * height * width]`.
    pub pixels: Vec<f32>,
    /// Image height.
    pub height: usize,
    /// Image width.
    pub width: usize,
    /// Integer class label.
    pub label: i32,
}

/// List-backed image dataset decoding PNG/JPEG/WebP files via the `image` crate into `[3, H, W]`.
#[derive(Debug, Clone)]
pub struct ImageDataset {
    entries: Vec<(PathBuf, i32)>,
    resize_hw: Option<(u32, u32)>,
}

impl ImageDataset {
    /// Creates an [`ImageDataset`] from `(path, class_label)` pairs with optional `(H, W)` resize.
    #[must_use]
    pub const fn new(entries: Vec<(PathBuf, i32)>, resize_hw: Option<(u32, u32)>) -> Self {
        Self { entries, resize_hw }
    }
}

impl Dataset for ImageDataset {
    type Item = ImageSample;

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        let (path, label) = self
            .entries
            .get(index)
            .ok_or_else(|| DataError::InvalidData(format!("image index {index} out of range")))?;
        let mut img = image::open(path)?;
        if let Some((h, w)) = self.resize_hw {
            img = img.resize_exact(w, h, image::imageops::FilterType::Triangle);
        }
        let rgb = img.to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let mut pixels = vec![0.0_f32; 3 * h * w];
        for (y, row) in rgb.rows().enumerate() {
            for (x, p) in row.enumerate() {
                pixels[y * w + x] = f32::from(p[0]) / 255.0;
                pixels[h * w + y * w + x] = f32::from(p[1]) / 255.0;
                pixels[2 * h * w + y * w + x] = f32::from(p[2]) / 255.0;
            }
        }
        Ok(ImageSample {
            pixels,
            height: h,
            width: w,
            label: *label,
        })
    }
}

/// Decoded mono PCM audio waveform sample normalized to `[-1.0, 1.0]`.
#[derive(Debug, Clone)]
pub struct AudioSample {
    /// Normalized mono PCM waveform.
    pub samples: Vec<f32>,
    /// Sample rate in Hz.
    pub sample_rate: u32,
}

/// WAV audio dataset backed by `hound`.
#[derive(Debug, Clone)]
pub struct WavAudioDataset {
    paths: Vec<PathBuf>,
}

impl WavAudioDataset {
    /// Creates a [`WavAudioDataset`] over a list of `.wav` file paths.
    #[must_use]
    pub const fn new(paths: Vec<PathBuf>) -> Self {
        Self { paths }
    }
}

impl Dataset for WavAudioDataset {
    type Item = AudioSample;

    fn len(&self) -> usize {
        self.paths.len()
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        let path = self
            .paths
            .get(index)
            .ok_or_else(|| DataError::InvalidData(format!("wav index {index} out of range")))?;
        let mut reader = hound::WavReader::open(path)?;
        let spec = reader.spec();
        let raw: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => reader
                .samples::<f32>()
                .collect::<std::result::Result<Vec<_>, _>>()?,
            hound::SampleFormat::Int => {
                let scale = 1.0_f32 / f32::from(i16::MAX);
                reader
                    .samples::<i16>()
                    .map(|s| s.map(|v| f32::from(v) * scale))
                    .collect::<std::result::Result<Vec<_>, _>>()?
            }
        };
        let channels = (spec.channels as usize).max(1);
        let mono = if channels == 1 {
            raw
        } else {
            raw.chunks_exact(channels)
                .map(|c| c.iter().sum::<f32>() / (channels as f32))
                .collect()
        };
        Ok(AudioSample {
            samples: mono,
            sample_rate: spec.sample_rate,
        })
    }
}

/// Multi-format parallel audio dataset backed by `symphonia` (WAV, FLAC, MP3, OGG/Vorbis, AAC,
/// ALAC, M4A, PCM) with automatic mono downmix and `rayon` batch decoding (`clade:PLAN-125`
/// PR-7.1).
#[derive(Debug, Clone)]
pub struct SymphoniaAudioDataset {
    paths: Vec<PathBuf>,
}

impl SymphoniaAudioDataset {
    /// Creates a [`SymphoniaAudioDataset`] over a list of audio file paths.
    #[must_use]
    pub const fn new(paths: Vec<PathBuf>) -> Self {
        Self { paths }
    }

    /// Decodes a single audio file path into normalized mono `f32` PCM samples using `symphonia`.
    ///
    /// # Errors
    /// Returns [`DataError`] on unsupported format, I/O error, or corrupt audio stream.
    #[allow(clippy::disallowed_types)]
    pub fn decode_file(path: &Path) -> Result<AudioSample> {
        let file = File::open(path)?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());
        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
        let probed = symphonia::default::get_probe()
            .format(
                &hint,
                mss,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .map_err(|e| DataError::InvalidData(format!("symphonia probe failed: {e}")))?;
        let mut format = probed.format;
        let track = format
            .tracks()
            .iter()
            .find(|t| {
                t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL
                    && t.codec_params.sample_rate.is_some()
            })
            .or_else(|| {
                format
                    .tracks()
                    .iter()
                    .find(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
            })
            .ok_or_else(|| DataError::InvalidData("audio file has no audio track".to_owned()))?;
        let track_id = track.id;
        let mut sample_rate = track.codec_params.sample_rate.unwrap_or(0);
        let mut decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &DecoderOptions::default())
            .map_err(|e| DataError::InvalidData(format!("symphonia decoder init failed: {e}")))?;

        let mut mono = Vec::new();
        let mut sbuf: Option<SampleBuffer<f32>> = None;
        let mut reset_count = 0_usize;
        let mut decode_errors = 0_usize;
        loop {
            let packet = match format.next_packet() {
                Ok(p) => p,
                Err(SymphoniaError::IoError(err))
                    if err.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    break;
                }
                Err(SymphoniaError::ResetRequired) => {
                    reset_count += 1;
                    if reset_count > 4 {
                        return Err(DataError::InvalidData(
                            "symphonia stream exceeded max decoder resets".to_owned(),
                        ));
                    }
                    decoder.reset();
                    continue;
                }
                Err(e) => {
                    return Err(DataError::InvalidData(format!(
                        "symphonia packet read failed: {e}"
                    )));
                }
            };
            if packet.track_id() != track_id {
                continue;
            }
            let decoded = match decoder.decode(&packet) {
                Ok(d) => d,
                Err(SymphoniaError::DecodeError(msg)) => {
                    decode_errors += 1;
                    if decode_errors > 8 {
                        return Err(DataError::InvalidData(format!(
                            "symphonia exceeded max packet decode errors: {msg}"
                        )));
                    }
                    continue;
                }
                Err(e) => {
                    return Err(DataError::InvalidData(format!(
                        "symphonia decode failed: {e}"
                    )));
                }
            };
            let spec = *decoded.spec();
            if sample_rate == 0 {
                sample_rate = spec.rate;
            }
            let channels = spec.channels.count().max(1);
            let cap = decoded.capacity() as u64;
            let buf = match sbuf {
                Some(ref mut existing) if (existing.capacity() as u64) >= cap => existing,
                _ => {
                    sbuf = Some(SampleBuffer::<f32>::new(cap, spec));
                    sbuf.as_mut().ok_or_else(|| {
                        DataError::InvalidData("sample buffer init failed".to_owned())
                    })?
                }
            };
            buf.copy_interleaved_ref(decoded);
            let samples = buf.samples();
            if channels == 1 {
                mono.extend_from_slice(samples);
            } else {
                for frame in samples.chunks_exact(channels) {
                    let avg = frame.iter().sum::<f32>() / (channels as f32);
                    mono.push(avg);
                }
            }
        }
        if mono.is_empty() && decode_errors > 0 {
            return Err(DataError::InvalidData(
                "symphonia produced zero samples due to decode errors".to_owned(),
            ));
        }
        Ok(AudioSample {
            samples: mono,
            sample_rate: if sample_rate > 0 { sample_rate } else { 16_000 },
        })
    }

    /// Decodes a batch of sample indices in parallel across CPU cores via `rayon`.
    ///
    /// # Errors
    /// Propagates the first decode or out-of-bounds error encountered.
    pub fn decode_batch_parallel(&self, indices: &[usize]) -> Result<Vec<AudioSample>> {
        indices.par_iter().map(|&i| self.get(i)).collect()
    }
}

impl Dataset for SymphoniaAudioDataset {
    type Item = AudioSample;

    fn len(&self) -> usize {
        self.paths.len()
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        let path = self
            .paths
            .get(index)
            .ok_or_else(|| DataError::InvalidData(format!("audio index {index} out of range")))?;
        Self::decode_file(path)
    }
}

fn parquet_field_to_json(field: &Field) -> serde_json::Value {
    match field {
        Field::Null => serde_json::Value::Null,
        Field::Bool(v) => serde_json::Value::Bool(*v),
        Field::Byte(v) => serde_json::Value::from(*v),
        Field::Short(v) => serde_json::Value::from(*v),
        Field::Int(v) => serde_json::Value::from(*v),
        Field::Long(v) => serde_json::Value::from(*v),
        Field::UByte(v) => serde_json::Value::from(*v),
        Field::UShort(v) => serde_json::Value::from(*v),
        Field::UInt(v) => serde_json::Value::from(*v),
        Field::ULong(v) => serde_json::Value::from(*v),
        Field::Float16(v) => serde_json::Value::from(f32::from(*v)),
        Field::Float(v) => serde_json::Value::from(*v),
        Field::Double(v) => serde_json::Value::from(*v),
        Field::Str(s) => serde_json::Value::String(s.clone()),
        Field::Bytes(b) => serde_json::Value::Array(
            b.data()
                .iter()
                .map(|&x| serde_json::Value::from(x))
                .collect(),
        ),
        Field::ListInternal(list) => {
            serde_json::Value::Array(list.elements().iter().map(parquet_field_to_json).collect())
        }
        Field::Group(row) => {
            let mut map = serde_json::Map::new();
            for (k, v) in row.get_column_iter() {
                map.insert(k.clone(), parquet_field_to_json(v));
            }
            serde_json::Value::Object(map)
        }
        Field::MapInternal(m) => {
            let mut map = serde_json::Map::new();
            for (k, v) in m.entries() {
                let key = match k {
                    Field::Str(s) => s.clone(),
                    other => other.to_string(),
                };
                map.insert(key, parquet_field_to_json(v));
            }
            serde_json::Value::Object(map)
        }
        other => serde_json::Value::String(other.to_string()),
    }
}

/// Columnar Parquet dataset loading rows into structured JSON objects (`clade:PLAN-125` PR-7.1).
#[derive(Debug, Clone)]
pub struct ParquetRowDataset {
    rows: Vec<serde_json::Map<String, serde_json::Value>>,
}

impl ParquetRowDataset {
    /// Opens and decodes all rows from a `.parquet` file into structured JSON row maps.
    ///
    /// # Errors
    /// Propagates filesystem or Parquet decoding errors.
    #[allow(clippy::disallowed_types)]
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let reader = SerializedFileReader::new(file)
            .map_err(|e| DataError::InvalidData(format!("parquet open failed: {e}")))?;
        let iter = reader
            .get_row_iter(None)
            .map_err(|e| DataError::InvalidData(format!("parquet row iter failed: {e}")))?;
        let mut rows = Vec::new();
        for row_res in iter {
            let row = row_res
                .map_err(|e| DataError::InvalidData(format!("parquet row decode failed: {e}")))?;
            let mut map = serde_json::Map::new();
            for (name, field) in row.get_column_iter() {
                map.insert(name.clone(), parquet_field_to_json(field));
            }
            rows.push(map);
        }
        Ok(Self { rows })
    }
}

impl Dataset for ParquetRowDataset {
    type Item = serde_json::Map<String, serde_json::Value>;

    fn len(&self) -> usize {
        self.rows.len()
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        self.rows.get(index).cloned().ok_or_else(|| {
            DataError::InvalidData(format!(
                "parquet index {index} out of range (len={})",
                self.rows.len()
            ))
        })
    }
}
