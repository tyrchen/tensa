//! Core [`Dataset`] trait and built-in multimodal datasets (`InMemoryDataset`, `JsonlDataset`,
//! `ImageFolderDataset`, `WavAudioDataset`) (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use std::{
    fs::File,
    io::{BufRead, BufReader, Seek, SeekFrom},
    path::{Path, PathBuf},
};

use serde::de::DeserializeOwned;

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

/// O(1) random-access byte-offset indexed JSONL dataset (never loads the full file into RAM).
#[derive(Debug)]
pub struct JsonlDataset<T> {
    path: PathBuf,
    offsets: Vec<u64>,
    _marker: std::marker::PhantomData<fn() -> T>,
}

impl<T: DeserializeOwned + Send + Sync> JsonlDataset<T> {
    /// Scans line byte offsets once so arbitrary shuffled indices read in O(1) seek time.
    ///
    /// # Errors
    /// Propagates filesystem I/O errors.
    #[allow(clippy::disallowed_types)]
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let mut reader = BufReader::new(file);
        let mut offsets = Vec::new();
        let mut line = String::new();
        loop {
            let pos = reader.stream_position()?;
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            if !line.trim().is_empty() {
                offsets.push(pos);
            }
        }
        Ok(Self {
            path,
            offsets,
            _marker: std::marker::PhantomData,
        })
    }
}

impl<T: DeserializeOwned + Send + Sync> Dataset for JsonlDataset<T> {
    type Item = T;

    fn len(&self) -> usize {
        self.offsets.len()
    }

    #[allow(clippy::disallowed_types)]
    fn get(&self, index: usize) -> Result<Self::Item> {
        let &off = self.offsets.get(index).ok_or_else(|| {
            DataError::InvalidData(format!(
                "jsonl index {index} out of range (len={})",
                self.offsets.len()
            ))
        })?;
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(off))?;
        let mut reader = BufReader::new(file);
        let mut line = String::new();
        reader.read_line(&mut line)?;
        Ok(serde_json::from_str(line.trim())?)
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
