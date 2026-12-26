//! Lance columnar multimodal audio dataset backend (`tensa-data/lance`).
//!
//! Provides O(1) random-access `Dataset<Item = MultimodalAudioRecord>` reads for multi-threaded
//! shuffled [`crate::DataLoader`] prefetching, normalized 16-bit PCM waveform storage, full
//! linguistic/speaker metadata preservation across model/vocab upgrades, and zero-rewrite
//! incremental feature/embedding column merges backed by `lance` + Apache Arrow.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int16Array, Int32Array, ListArray,
    RecordBatch, RecordBatchIterator, StringArray, UInt32Array,
    builder::{Float32Builder, Int16Builder, Int32Builder, ListBuilder},
};
use arrow_schema::{DataType, Field, Schema};
use lance::dataset::{ProjectionRequest, WriteMode, WriteParams};

use crate::{
    dataset::Dataset,
    error::{DataError, Result},
};

/// Canonical multimodal audio training record stored in Lance columnar format.
///
/// Preserves raw transcript, language, speaker, sample rate, normalized 16-bit PCM waveform, and
/// optional aligned acoustic/phonetic features so one dataset can be reused across any TTS/ASR
/// architecture without re-transcribing or rewriting audio blobs.
#[derive(Debug, Clone, PartialEq)]
pub struct MultimodalAudioRecord {
    /// Unique stable clip identifier (also used as join key for zero-rewrite column merges).
    pub id: String,
    /// Canonical raw transcript text.
    pub text: String,
    /// Language / code-switch tag (e.g. `"zh"`, `"en"`, `"mix"`).
    pub lang: String,
    /// Speaker identifier or voice label.
    pub speaker: String,
    /// Waveform sample rate in Hz (e.g. `24_000`).
    pub sample_rate: u32,
    /// Normalized mono 16-bit PCM waveform (`[-32767, 32767]`).
    pub wav_pcm16: Vec<i16>,
    /// Optional 80 Hz F0 pitch contour in Hz (`0.0` for unvoiced; empty when absent).
    pub f0_hz: Vec<f32>,
    /// Optional aligned phoneme token IDs (empty when absent).
    pub phoneme_ids: Vec<i32>,
    /// Optional per-phoneme frame durations (empty when absent).
    pub durations: Vec<i32>,
    /// Acoustic domain identifier (`0 = synthetic/distilled`, `1 = real studio`).
    pub domain: u32,
}

impl MultimodalAudioRecord {
    /// Converts a mono FP32 waveform into clipping-safe 16-bit PCM (`i16`).
    ///
    /// Handles both `[-1.0, 1.0]` float waveforms and unnormalized int16-scale floats (`peak >
    /// 2.0`), clamping safely to `[-1.0, 1.0]` before quantization.
    #[must_use]
    pub fn wav_from_f32_normalized(samples: &[f32]) -> Vec<i16> {
        let peak = samples.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let scale = if peak > 16.0 {
            if peak <= 40_000.0 {
                1.0 / 32_768.0
            } else {
                1.0 / peak
            }
        } else if peak > 1.0 {
            0.999 / peak
        } else {
            1.0
        };
        samples
            .iter()
            .map(|&v| ((v * scale).clamp(-1.0, 1.0) * 32_767.0).round() as i16)
            .collect()
    }

    /// Decodes the stored 16-bit PCM waveform back into normalized FP32 samples in `[-1.0, 1.0]`.
    #[must_use]
    pub fn wav_to_f32(&self) -> Vec<f32> {
        let inv = 1.0_f32 / 32_767.0;
        self.wav_pcm16.iter().map(|&v| f32::from(v) * inv).collect()
    }
}

/// Write mode when creating or updating a [`LanceAudioDataset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LanceWriteMode {
    /// Create a brand-new Lance dataset (fails if it already exists).
    Create,
    /// Append new rows to an existing Lance dataset as a new version snapshot.
    Append,
    /// Overwrite an existing Lance dataset cleanly as a new version snapshot.
    Overwrite,
}

impl From<LanceWriteMode> for WriteMode {
    fn from(mode: LanceWriteMode) -> Self {
        match mode {
            LanceWriteMode::Create => Self::Create,
            LanceWriteMode::Append => Self::Append,
            LanceWriteMode::Overwrite => Self::Overwrite,
        }
    }
}

fn audio_record_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("lang", DataType::Utf8, false),
        Field::new("speaker", DataType::Utf8, false),
        Field::new("sample_rate", DataType::UInt32, false),
        Field::new(
            "wav_pcm16",
            DataType::List(Arc::new(Field::new("item", DataType::Int16, true))),
            false,
        ),
        Field::new(
            "f0_hz",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
            false,
        ),
        Field::new(
            "phoneme_ids",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            false,
        ),
        Field::new(
            "durations",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            false,
        ),
        Field::new("domain", DataType::UInt32, false),
    ]))
}

const CORE_COLUMNS: [&str; 10] = [
    "id",
    "text",
    "lang",
    "speaker",
    "sample_rate",
    "wav_pcm16",
    "f0_hz",
    "phoneme_ids",
    "durations",
    "domain",
];

fn records_to_batch(records: &[MultimodalAudioRecord]) -> Result<RecordBatch> {
    if records.is_empty() {
        return Err(DataError::InvalidData(
            "cannot write empty MultimodalAudioRecord slice to Lance".into(),
        ));
    }
    let ids = StringArray::from_iter_values(records.iter().map(|r| r.id.as_str()));
    let texts = StringArray::from_iter_values(records.iter().map(|r| r.text.as_str()));
    let langs = StringArray::from_iter_values(records.iter().map(|r| r.lang.as_str()));
    let speakers = StringArray::from_iter_values(records.iter().map(|r| r.speaker.as_str()));
    let srs = UInt32Array::from_iter_values(records.iter().map(|r| r.sample_rate));
    let doms = UInt32Array::from_iter_values(records.iter().map(|r| r.domain));

    let mut wav_b = ListBuilder::new(Int16Builder::new());
    let mut f0_b = ListBuilder::new(Float32Builder::new());
    let mut pid_b = ListBuilder::new(Int32Builder::new());
    let mut dur_b = ListBuilder::new(Int32Builder::new());
    for r in records {
        for &v in &r.wav_pcm16 {
            wav_b.values().append_value(v);
        }
        wav_b.append(true);

        for &v in &r.f0_hz {
            f0_b.values().append_value(v);
        }
        f0_b.append(true);

        for &v in &r.phoneme_ids {
            pid_b.values().append_value(v);
        }
        pid_b.append(true);

        for &v in &r.durations {
            dur_b.values().append_value(v);
        }
        dur_b.append(true);
    }

    let schema = audio_record_schema();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(ids) as ArrayRef,
            Arc::new(texts),
            Arc::new(langs),
            Arc::new(speakers),
            Arc::new(srs),
            Arc::new(wav_b.finish()),
            Arc::new(f0_b.finish()),
            Arc::new(pid_b.finish()),
            Arc::new(dur_b.finish()),
            Arc::new(doms),
        ],
    )
    .map_err(|e| DataError::Lance(format!("arrow RecordBatch build failed: {e}")))
}

fn downcast_col<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a T> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| DataError::Lance(format!("missing column '{name}' in Lance batch")))?;
    col.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| DataError::Lance(format!("column '{name}' has unexpected Arrow type")))
}

fn batch_to_records(batch: &RecordBatch) -> Result<Vec<MultimodalAudioRecord>> {
    let ids = downcast_col::<StringArray>(batch, "id")?;
    let texts = downcast_col::<StringArray>(batch, "text")?;
    let langs = downcast_col::<StringArray>(batch, "lang")?;
    let speakers = downcast_col::<StringArray>(batch, "speaker")?;
    let srs = downcast_col::<UInt32Array>(batch, "sample_rate")?;
    let wavs = downcast_col::<ListArray>(batch, "wav_pcm16")?;
    let f0s = downcast_col::<ListArray>(batch, "f0_hz")?;
    let pids = downcast_col::<ListArray>(batch, "phoneme_ids")?;
    let durs = downcast_col::<ListArray>(batch, "durations")?;
    let doms = downcast_col::<UInt32Array>(batch, "domain")?;

    let mut out = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let wav_arr = wavs.value(row);
        let wav_vals = wav_arr
            .as_any()
            .downcast_ref::<Int16Array>()
            .ok_or_else(|| DataError::Lance("wav_pcm16 element type is not Int16".into()))?;
        let f0_arr = f0s.value(row);
        let f0_vals = f0_arr
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| DataError::Lance("f0_hz element type is not Float32".into()))?;
        let pid_arr = pids.value(row);
        let pid_vals = pid_arr
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| DataError::Lance("phoneme_ids element type is not Int32".into()))?;
        let dur_arr = durs.value(row);
        let dur_vals = dur_arr
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| DataError::Lance("durations element type is not Int32".into()))?;

        out.push(MultimodalAudioRecord {
            id: ids.value(row).to_string(),
            text: texts.value(row).to_string(),
            lang: langs.value(row).to_string(),
            speaker: speakers.value(row).to_string(),
            sample_rate: srs.value(row),
            wav_pcm16: wav_vals.values().to_vec(),
            f0_hz: f0_vals.values().to_vec(),
            phoneme_ids: pid_vals.values().to_vec(),
            durations: dur_vals.values().to_vec(),
            domain: doms.value(row),
        });
    }
    Ok(out)
}

fn build_runtime() -> Result<Arc<tokio::runtime::Runtime>> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| DataError::Lance(format!("failed to create tokio runtime: {e}")))?;
    Ok(Arc::new(rt))
}

/// O(1) random-access Lance columnar multimodal audio dataset compatible with
/// [`crate::DataLoader`].
pub struct LanceAudioDataset {
    uri: String,
    dataset: lance::Dataset,
    num_rows: usize,
    rt: Arc<tokio::runtime::Runtime>,
}

impl std::fmt::Debug for LanceAudioDataset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LanceAudioDataset")
            .field("uri", &self.uri)
            .field("version", &self.version())
            .field("num_rows", &self.num_rows)
            .finish_non_exhaustive()
    }
}

impl LanceAudioDataset {
    /// Opens an existing Lance dataset from a local directory path or remote URI (e.g. `hf://...`).
    ///
    /// # Errors
    /// Propagates Lance I/O or schema errors.
    pub fn open(uri: impl AsRef<str>) -> Result<Self> {
        let uri_s = uri.as_ref().to_string();
        let rt = build_runtime()?;
        let (dataset, num_rows) = rt.block_on(async {
            let ds = lance::Dataset::open(&uri_s)
                .await
                .map_err(|e| DataError::Lance(format!("open '{uri_s}' failed: {e}")))?;
            let n = ds
                .count_rows(None)
                .await
                .map_err(|e| DataError::Lance(format!("count_rows failed: {e}")))?;
            Ok::<_, DataError>((ds, n))
        })?;
        Ok(Self {
            uri: uri_s,
            dataset,
            num_rows,
            rt,
        })
    }

    /// Writes `records` into a Lance dataset at `uri` using the requested [`LanceWriteMode`].
    ///
    /// # Errors
    /// Returns [`DataError::InvalidData`] if `records` is empty, or [`DataError::Lance`] on storage
    /// failure.
    pub fn write_records(
        uri: impl AsRef<str>,
        records: &[MultimodalAudioRecord],
        mode: LanceWriteMode,
    ) -> Result<Self> {
        let uri_s = uri.as_ref().to_string();
        let batch = records_to_batch(records)?;
        let schema = batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let rt = build_runtime()?;
        let params = WriteParams {
            mode: mode.into(),
            ..Default::default()
        };
        let (dataset, num_rows) = rt.block_on(async {
            let ds = lance::Dataset::write(reader, uri_s.as_str(), Some(params))
                .await
                .map_err(|e| DataError::Lance(format!("write '{uri_s}' failed: {e}")))?;
            let n = ds
                .count_rows(None)
                .await
                .map_err(|e| DataError::Lance(format!("count_rows failed: {e}")))?;
            Ok::<_, DataError>((ds, n))
        })?;
        Ok(Self {
            uri: uri_s,
            dataset,
            num_rows,
            rt,
        })
    }

    /// Current Lance dataset version snapshot number.
    #[must_use]
    pub fn version(&self) -> u64 {
        self.dataset.version().version
    }

    /// Underlying dataset URI or path.
    #[must_use]
    pub fn uri(&self) -> &str {
        &self.uri
    }

    /// Names of all top-level columns currently present in the dataset schema.
    #[must_use]
    pub fn column_names(&self) -> Vec<String> {
        self.dataset
            .schema()
            .fields
            .iter()
            .map(|f| f.name.clone())
            .collect()
    }

    /// Vectorized O(1) random access for a batch of 0-based row indices in one Lance I/O call.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidData`] if any index is out of range, or [`DataError::Lance`] on
    /// I/O error.
    pub fn take_batch(&self, indices: &[usize]) -> Result<Vec<MultimodalAudioRecord>> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        let mut row_idx = Vec::with_capacity(indices.len());
        for &i in indices {
            if i >= self.num_rows {
                return Err(DataError::InvalidData(format!(
                    "lance index {i} out of range (len={})",
                    self.num_rows
                )));
            }
            row_idx.push(i as u64);
        }
        let proj = ProjectionRequest::from_columns(CORE_COLUMNS, self.dataset.schema());
        let batch = self.rt.block_on(async {
            self.dataset
                .take(&row_idx, proj)
                .await
                .map_err(|e| DataError::Lance(format!("take failed: {e}")))
        })?;
        batch_to_records(&batch)
    }

    /// Zero-rewrite incremental merge of a scalar `Float32` feature column (e.g. `utmos_score`,
    /// `dtw_sim`) joined by `id`, returning the new Lance version number.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidData`] on empty or length-mismatched inputs, or
    /// [`DataError::Lance`] on merge failure.
    pub fn merge_f32_column(
        &mut self,
        col_name: &str,
        ids: &[String],
        values: &[f32],
    ) -> Result<u64> {
        if col_name.trim().is_empty() || ids.is_empty() || ids.len() != values.len() {
            return Err(DataError::InvalidData(format!(
                "invalid merge_f32_column '{col_name}': ids={} values={}",
                ids.len(),
                values.len()
            )));
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new(col_name, DataType::Float32, false),
        ]));
        let id_arr = StringArray::from_iter_values(ids.iter().map(String::as_str));
        let val_arr = Float32Array::from(values.to_vec());
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(id_arr) as ArrayRef, Arc::new(val_arr)],
        )
        .map_err(|e| DataError::Lance(format!("merge_f32 batch build failed: {e}")))?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        self.rt.block_on(async {
            self.dataset
                .merge(reader, "id", "id")
                .await
                .map_err(|e| DataError::Lance(format!("merge column '{col_name}' failed: {e}")))
        })?;
        Ok(self.version())
    }

    /// Zero-rewrite incremental merge of a fixed-dimension `Float32` embedding column (e.g.
    /// 192-dim speaker embeddings) joined by `id`, returning the new Lance version number.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidData`] on invalid dimension or length mismatch, or
    /// [`DataError::Lance`] on merge failure.
    pub fn merge_embedding_column(
        &mut self,
        col_name: &str,
        dim: i32,
        ids: &[String],
        flat_values: &[f32],
    ) -> Result<u64> {
        if col_name.trim().is_empty()
            || dim <= 0
            || ids.is_empty()
            || flat_values.len() != ids.len() * (dim as usize)
        {
            return Err(DataError::InvalidData(format!(
                "invalid merge_embedding_column '{col_name}': dim={dim} ids={} flat={}",
                ids.len(),
                flat_values.len()
            )));
        }
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let fsl = FixedSizeListArray::try_new(
            Arc::clone(&item_field),
            dim,
            Arc::new(Float32Array::from(flat_values.to_vec())) as ArrayRef,
            None,
        )
        .map_err(|e| DataError::Lance(format!("FixedSizeListArray build failed: {e}")))?;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new(col_name, DataType::FixedSizeList(item_field, dim), false),
        ]));
        let id_arr = StringArray::from_iter_values(ids.iter().map(String::as_str));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(id_arr) as ArrayRef, Arc::new(fsl)],
        )
        .map_err(|e| DataError::Lance(format!("merge_embedding batch build failed: {e}")))?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        self.rt.block_on(async {
            self.dataset
                .merge(reader, "id", "id")
                .await
                .map_err(|e| DataError::Lance(format!("merge column '{col_name}' failed: {e}")))
        })?;
        Ok(self.version())
    }

    /// Reads a scalar `Float32` column (e.g. merged `utmos_score`) for the requested row indices.
    ///
    /// # Errors
    /// Propagates index bounds or Lance/Arrow type errors.
    pub fn read_f32_column(&self, col_name: &str, indices: &[usize]) -> Result<Vec<f32>> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        let mut row_idx = Vec::with_capacity(indices.len());
        for &i in indices {
            if i >= self.num_rows {
                return Err(DataError::InvalidData(format!(
                    "lance index {i} out of range (len={})",
                    self.num_rows
                )));
            }
            row_idx.push(i as u64);
        }
        let proj = ProjectionRequest::from_columns([col_name], self.dataset.schema());
        let batch = self.rt.block_on(async {
            self.dataset
                .take(&row_idx, proj)
                .await
                .map_err(|e| DataError::Lance(format!("take column '{col_name}' failed: {e}")))
        })?;
        let arr = downcast_col::<Float32Array>(&batch, col_name)?;
        Ok(arr.values().to_vec())
    }

    /// Zero-rewrite incremental merge of a scalar `UInt32` column (e.g. `sample_weight`,
    /// `spk_id`) joined by `id`, returning the new Lance version number.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidData`] on empty or length-mismatched inputs, or
    /// [`DataError::Lance`] on merge failure.
    pub fn merge_u32_column(
        &mut self,
        col_name: &str,
        ids: &[String],
        values: &[u32],
    ) -> Result<u64> {
        if col_name.trim().is_empty() || ids.is_empty() || ids.len() != values.len() {
            return Err(DataError::InvalidData(format!(
                "invalid merge_u32_column '{col_name}': ids={} values={}",
                ids.len(),
                values.len()
            )));
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new(col_name, DataType::UInt32, false),
        ]));
        let id_arr = StringArray::from_iter_values(ids.iter().map(String::as_str));
        let val_arr = UInt32Array::from(values.to_vec());
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(id_arr) as ArrayRef, Arc::new(val_arr)],
        )
        .map_err(|e| DataError::Lance(format!("merge_u32 batch build failed: {e}")))?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        self.rt.block_on(async {
            self.dataset
                .merge(reader, "id", "id")
                .await
                .map_err(|e| DataError::Lance(format!("merge column '{col_name}' failed: {e}")))
        })?;
        Ok(self.version())
    }

    /// Reads a scalar `UInt32` column for the requested row indices.
    ///
    /// # Errors
    /// Propagates index bounds or Lance/Arrow type errors.
    pub fn read_u32_column(&self, col_name: &str, indices: &[usize]) -> Result<Vec<u32>> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        let mut row_idx = Vec::with_capacity(indices.len());
        for &i in indices {
            if i >= self.num_rows {
                return Err(DataError::InvalidData(format!(
                    "lance index {i} out of range (len={})",
                    self.num_rows
                )));
            }
            row_idx.push(i as u64);
        }
        let proj = ProjectionRequest::from_columns([col_name], self.dataset.schema());
        let batch = self.rt.block_on(async {
            self.dataset
                .take(&row_idx, proj)
                .await
                .map_err(|e| DataError::Lance(format!("take column '{col_name}' failed: {e}")))
        })?;
        let arr = downcast_col::<UInt32Array>(&batch, col_name)?;
        Ok(arr.values().to_vec())
    }

    /// Zero-rewrite incremental merge of a variable-length `List<Float32>` feature column
    /// (e.g. flattened per-frame `mcep`, `bap`, `log_f0`, `voicing`, `energy`) joined by `id`,
    /// returning the new Lance version number.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidData`] on empty or length-mismatched inputs, or
    /// [`DataError::Lance`] on merge failure.
    pub fn merge_f32_list_column(
        &mut self,
        col_name: &str,
        ids: &[String],
        lists: &[Vec<f32>],
    ) -> Result<u64> {
        if col_name.trim().is_empty() || ids.is_empty() || ids.len() != lists.len() {
            return Err(DataError::InvalidData(format!(
                "invalid merge_f32_list_column '{col_name}': ids={} lists={}",
                ids.len(),
                lists.len()
            )));
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new(
                col_name,
                DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                false,
            ),
        ]));
        let id_arr = StringArray::from_iter_values(ids.iter().map(String::as_str));
        let mut lb = ListBuilder::new(Float32Builder::new());
        for vals in lists {
            for &v in vals {
                lb.values().append_value(v);
            }
            lb.append(true);
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(id_arr) as ArrayRef, Arc::new(lb.finish())],
        )
        .map_err(|e| DataError::Lance(format!("merge_f32_list batch build failed: {e}")))?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        self.rt.block_on(async {
            self.dataset
                .merge(reader, "id", "id")
                .await
                .map_err(|e| DataError::Lance(format!("merge column '{col_name}' failed: {e}")))
        })?;
        Ok(self.version())
    }

    /// Reads a variable-length `List<Float32>` feature column for the requested row indices.
    ///
    /// # Errors
    /// Propagates index bounds or Lance/Arrow type errors.
    pub fn read_f32_list_column(&self, col_name: &str, indices: &[usize]) -> Result<Vec<Vec<f32>>> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        let mut row_idx = Vec::with_capacity(indices.len());
        for &i in indices {
            if i >= self.num_rows {
                return Err(DataError::InvalidData(format!(
                    "lance index {i} out of range (len={})",
                    self.num_rows
                )));
            }
            row_idx.push(i as u64);
        }
        let proj = ProjectionRequest::from_columns([col_name], self.dataset.schema());
        let batch = self.rt.block_on(async {
            self.dataset
                .take(&row_idx, proj)
                .await
                .map_err(|e| DataError::Lance(format!("take column '{col_name}' failed: {e}")))
        })?;
        let list_arr = downcast_col::<ListArray>(&batch, col_name)?;
        let mut out = Vec::with_capacity(list_arr.len());
        for row in 0..list_arr.len() {
            let vals = list_arr.value(row);
            let f32s = vals
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| {
                    DataError::Lance(format!("column '{col_name}' element type is not Float32"))
                })?;
            out.push(f32s.values().to_vec());
        }
        Ok(out)
    }
}

impl Dataset for LanceAudioDataset {
    type Item = MultimodalAudioRecord;

    fn len(&self) -> usize {
        self.num_rows
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        let mut batch = self.take_batch(&[index])?;
        batch
            .pop()
            .ok_or_else(|| DataError::InvalidData(format!("lance row {index} missing")))
    }
}
