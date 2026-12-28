//! Multi-threaded async prefetch [`DataLoader`] backed by `flume` bounded queues so the GPU
//! never stalls waiting on CPU decoding or collation (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs::File,
    io::Write,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
};

use serde::{Deserialize, Serialize};

use crate::{
    dataset::Dataset,
    error::{DataError, Result},
    sampler::{BatchSampler, BucketBatchSampler, Sampler},
};

static CKPT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Configuration for [`DataLoader`].
#[derive(Debug, Clone, Copy)]
pub struct DataLoaderConfig {
    /// Number of samples per batch.
    pub batch_size: usize,
    /// Number of background decoding/collation worker threads (`>= 1`).
    pub num_workers: usize,
    /// Maximum pre-fetched batches buffered per worker.
    pub prefetch_factor: usize,
    /// Drop the trailing incomplete batch when `dataset.len() % batch_size != 0`.
    pub drop_last: bool,
}

impl Default for DataLoaderConfig {
    fn default() -> Self {
        Self {
            batch_size: 32,
            num_workers: 4,
            prefetch_factor: 2,
            drop_last: false,
        }
    }
}

/// Multi-threaded order-preserving prefetch iterator over collated batches.
pub struct DataLoader<B: Send + 'static> {
    rx: flume::Receiver<(usize, Result<B>)>,
    reorder: BTreeMap<usize, Result<B>>,
    next_batch_id: usize,
    total_batches: usize,
    workers: Vec<JoinHandle<()>>,
}

impl<B: Send + 'static> std::fmt::Debug for DataLoader<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DataLoader")
            .field("next_batch_id", &self.next_batch_id)
            .field("total_batches", &self.total_batches)
            .field("workers", &self.workers.len())
            .finish()
    }
}

/// Shared multi-threaded batch worker pool powering both [`DataLoader`] and
/// [`StatefulDataLoader`] (DRY).
fn spawn_batch_workers<D, B, C>(
    dataset: Arc<D>,
    batch_lists: Vec<Vec<usize>>,
    cfg: DataLoaderConfig,
    collate: C,
) -> DataLoader<B>
where
    D: Dataset + 'static,
    B: Send + 'static,
    C: Fn(Vec<D::Item>) -> Result<B> + Send + Sync + 'static,
{
    let total_batches = batch_lists.len();
    let n_workers = cfg.num_workers.max(1).min(total_batches.max(1));
    let queue_cap = (n_workers * cfg.prefetch_factor.max(1)).max(2);

    let (job_tx, job_rx) = flume::bounded::<(usize, Vec<usize>)>(total_batches.max(1));
    for (bid, idxs) in batch_lists.into_iter().enumerate() {
        let _ = job_tx.send((bid, idxs));
    }
    drop(job_tx);

    let (out_tx, out_rx) = flume::bounded::<(usize, Result<B>)>(queue_cap);
    let collate = Arc::new(collate);
    let mut workers = Vec::with_capacity(n_workers);
    for _ in 0..n_workers {
        let ds = Arc::clone(&dataset);
        let col = Arc::clone(&collate);
        let jrx = job_rx.clone();
        let otx = out_tx.clone();
        let handle = thread::spawn(move || {
            while let Ok((bid, idxs)) = jrx.recv() {
                let mut items = Vec::with_capacity(idxs.len());
                let mut err_opt = None;
                for idx in idxs {
                    match ds.get(idx) {
                        Ok(it) => items.push(it),
                        Err(e) => {
                            err_opt = Some(e);
                            break;
                        }
                    }
                }
                let res = match err_opt {
                    Some(e) => Err(e),
                    None => col(items),
                };
                if otx.send((bid, res)).is_err() {
                    break;
                }
            }
        });
        workers.push(handle);
    }
    drop(out_tx);

    DataLoader {
        rx: out_rx,
        reorder: BTreeMap::new(),
        next_batch_id: 0,
        total_batches,
        workers,
    }
}

impl<B: Send + 'static> DataLoader<B> {
    /// Launches background worker threads to decode and collate batches in parallel while yielding
    /// them in the exact deterministic sequence produced by `sampler`.
    #[must_use]
    pub fn start<D, C>(
        dataset: Arc<D>,
        sampler: &dyn Sampler,
        cfg: DataLoaderConfig,
        collate: C,
    ) -> Self
    where
        D: Dataset + 'static,
        C: Fn(Vec<D::Item>) -> Result<B> + Send + Sync + 'static,
    {
        let bs = cfg.batch_size.max(1);
        let all_indices = sampler.indices();
        let mut batch_lists: Vec<Vec<usize>> = Vec::new();
        for chunk in all_indices.chunks(bs) {
            if cfg.drop_last && chunk.len() < bs {
                break;
            }
            batch_lists.push(chunk.to_vec());
        }
        spawn_batch_workers(dataset, batch_lists, cfg, collate)
    }

    /// Total number of batches in this epoch.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.total_batches
    }

    /// Returns `true` when there are zero batches.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.total_batches == 0
    }
}

impl<B: Send + 'static> Iterator for DataLoader<B> {
    type Item = Result<B>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_batch_id >= self.total_batches {
            return None;
        }
        loop {
            if let Some(res) = self.reorder.remove(&self.next_batch_id) {
                self.next_batch_id += 1;
                return Some(res);
            }
            match self.rx.recv() {
                Ok((bid, res)) => {
                    self.reorder.insert(bid, res);
                }
                Err(_) => return None,
            }
        }
    }
}

impl<B: Send + 'static> Drop for DataLoader<B> {
    fn drop(&mut self) {
        // Drain channel receiver by replacing with an already-disconnected channel before joining
        let (_, empty_rx) = flume::bounded(0);
        self.rx = empty_rx;
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

/// Atomic, resumable cursor state persisted by [`StatefulDataLoader`] (`clade:PLAN-125` PR-7.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DataLoaderCheckpoint {
    /// Deterministic shuffle seed.
    pub seed: u64,
    /// Current 0-indexed epoch.
    pub epoch: u64,
    /// Exact number of batches already yielded to the training loop in this epoch.
    pub batches_consumed: usize,
    /// Exact number of samples already yielded to the training loop in this epoch.
    pub samples_consumed: usize,
}

impl DataLoaderCheckpoint {
    /// Atomically persists this checkpoint to `path` via temp-file + `sync_all()` + `rename()` so
    /// a mid-write crash can never leave a corrupt or half-written cursor file.
    ///
    /// # Errors
    /// Propagates serialization or filesystem I/O errors.
    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let payload = serde_json::to_vec_pretty(self)?;
        let seq = CKPT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("dataloader.ckpt");
        let tmp_path = path.with_file_name(format!(
            ".{file_name}.tmp.{}.{seq}",
            std::process::id()
        ));
        let write_res: Result<()> = (|| {
            let mut f = File::create(&tmp_path)?;
            f.write_all(&payload)?;
            f.sync_all()?;
            std::fs::rename(&tmp_path, path)?;
            #[cfg(unix)]
            if let Some(parent) = path.parent() {
                let dir_path = if parent.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    parent
                };
                if let Ok(dir_f) = File::open(dir_path) {
                    let _ = dir_f.sync_all();
                }
            }
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        Ok(())
    }

    /// Loads a previously saved [`DataLoaderCheckpoint`] from `path`.
    ///
    /// # Errors
    /// Propagates filesystem or JSON parsing errors.
    #[allow(clippy::disallowed_methods)]
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let ckpt: Self = serde_json::from_slice(&bytes)?;
        Ok(ckpt)
    }
}

/// Crash-safe, order-preserving multi-threaded [`StatefulDataLoader`] tracking exact
/// `(batches_consumed, samples_consumed)` cursors across arbitrary [`BatchSampler`]s with atomic
/// checkpoint persistence (`0` duplicated or dropped samples on mid-epoch kill & resume).
pub struct StatefulDataLoader<B: Send + 'static> {
    inner: DataLoader<(usize, B)>,
    seed: u64,
    epoch: u64,
    batches_consumed: usize,
    samples_consumed: usize,
}

impl<B: Send + 'static> std::fmt::Debug for StatefulDataLoader<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StatefulDataLoader")
            .field("seed", &self.seed)
            .field("epoch", &self.epoch)
            .field("batches_consumed", &self.batches_consumed)
            .field("samples_consumed", &self.samples_consumed)
            .finish()
    }
}

impl<B: Send + 'static> StatefulDataLoader<B> {
    /// Starts a [`StatefulDataLoader`] from pre-grouped [`BatchSampler`] batches, resuming cleanly
    /// from `checkpoint` (`batches_consumed` / `samples_consumed`).
    ///
    /// Note: callers pass a `BatchSampler` already positioned at `checkpoint.batches_consumed`
    /// (e.g. `BucketBatchSampler::with_batch_cursor(ckpt.batches_consumed)`), or call
    /// [`Self::from_batch_list`] directly.
    #[must_use]
    pub fn start_with_batch_sampler<D, C>(
        dataset: Arc<D>,
        batch_sampler: &dyn BatchSampler,
        cfg: DataLoaderConfig,
        checkpoint: DataLoaderCheckpoint,
        collate: C,
    ) -> Self
    where
        D: Dataset + 'static,
        C: Fn(Vec<D::Item>) -> Result<B> + Send + Sync + 'static,
    {
        let batch_lists = batch_sampler.batches();
        Self::from_batch_list(dataset, batch_lists, cfg, checkpoint, collate)
    }

    /// Starts a [`StatefulDataLoader`] from a [`BucketBatchSampler`] and [`DataLoaderCheckpoint`],
    /// automatically aligning the sampler to `checkpoint.epoch` and `checkpoint.batches_consumed`
    /// so callers never accidentally duplicate batches on resume.
    #[must_use]
    pub fn resume_bucket_sampler<D, C>(
        dataset: Arc<D>,
        sampler: BucketBatchSampler,
        cfg: DataLoaderConfig,
        checkpoint: DataLoaderCheckpoint,
        collate: C,
    ) -> Self
    where
        D: Dataset + 'static,
        C: Fn(Vec<D::Item>) -> Result<B> + Send + Sync + 'static,
    {
        let aligned = sampler
            .with_epoch(checkpoint.epoch)
            .with_batch_cursor(checkpoint.batches_consumed);
        Self::start_with_batch_sampler(dataset, &aligned, cfg, checkpoint, collate)
    }

    /// Starts a [`StatefulDataLoader`] directly over an explicit list of sample-index batches.
    #[must_use]
    pub fn from_batch_list<D, C>(
        dataset: Arc<D>,
        batch_lists: Vec<Vec<usize>>,
        cfg: DataLoaderConfig,
        checkpoint: DataLoaderCheckpoint,
        collate: C,
    ) -> Self
    where
        D: Dataset + 'static,
        C: Fn(Vec<D::Item>) -> Result<B> + Send + Sync + 'static,
    {
        let inner = spawn_batch_workers(dataset, batch_lists, cfg, move |items| {
            let count = items.len();
            collate(items).map(|b| (count, b))
        });
        Self {
            inner,
            seed: checkpoint.seed,
            epoch: checkpoint.epoch,
            batches_consumed: checkpoint.batches_consumed,
            samples_consumed: checkpoint.samples_consumed,
        }
    }

    /// Captures the exact resumable [`DataLoaderCheckpoint`] after the most recently yielded batch.
    #[must_use]
    pub const fn checkpoint(&self) -> DataLoaderCheckpoint {
        DataLoaderCheckpoint {
            seed: self.seed,
            epoch: self.epoch,
            batches_consumed: self.batches_consumed,
            samples_consumed: self.samples_consumed,
        }
    }

    /// Atomically persists the current loader cursor to `path`.
    ///
    /// # Errors
    /// Propagates atomic write errors.
    pub fn save_checkpoint_atomic(&self, path: &Path) -> Result<()> {
        self.checkpoint().save_atomic(path)
    }

    /// Remaining batches in this epoch from the current cursor.
    #[must_use]
    pub const fn remaining_batches(&self) -> usize {
        self.inner
            .total_batches
            .saturating_sub(self.inner.next_batch_id)
    }
}

impl<B: Send + 'static> Iterator for StatefulDataLoader<B> {
    type Item = Result<B>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.inner.next()? {
            Ok((count, batch)) => {
                self.batches_consumed = self.batches_consumed.saturating_add(1);
                self.samples_consumed = self.samples_consumed.saturating_add(count);
                Some(Ok(batch))
            }
            Err(e) => {
                // Advance batch cursor even on error so skipping a bad batch and resuming never
                // duplicates the subsequent batch.
                self.batches_consumed = self.batches_consumed.saturating_add(1);
                Some(Err(e))
            }
        }
    }
}

/// Validates that `checkpoint.batches_consumed` does not exceed total epoch batches.
///
/// # Errors
/// Returns [`DataError::InvalidData`] if `checkpoint.batches_consumed > total_batches`.
pub fn validate_dataloader_checkpoint(
    checkpoint: DataLoaderCheckpoint,
    total_batches: usize,
) -> Result<()> {
    if checkpoint.batches_consumed > total_batches {
        return Err(DataError::InvalidData(format!(
            "checkpoint batches_consumed {} exceeds epoch total_batches {total_batches}",
            checkpoint.batches_consumed
        )));
    }
    Ok(())
}
