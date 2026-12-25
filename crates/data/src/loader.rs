//! Multi-threaded async prefetch [`DataLoader`] backed by `flume` bounded queues so the GPU
//! never stalls waiting on CPU decoding or collation (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::Arc,
    thread::{self, JoinHandle},
};

use crate::{dataset::Dataset, error::Result, sampler::Sampler};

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
        let mut batch_jobs: Vec<(usize, Vec<usize>)> = Vec::new();
        for chunk in all_indices.chunks(bs) {
            if cfg.drop_last && chunk.len() < bs {
                break;
            }
            let bid = batch_jobs.len();
            batch_jobs.push((bid, chunk.to_vec()));
        }
        let total_batches = batch_jobs.len();
        let n_workers = cfg.num_workers.max(1).min(total_batches.max(1));
        let queue_cap = (n_workers * cfg.prefetch_factor.max(1)).max(2);

        let (job_tx, job_rx) = flume::bounded::<(usize, Vec<usize>)>(total_batches.max(1));
        for job in batch_jobs {
            let _ = job_tx.send(job);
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

        Self {
            rx: out_rx,
            reorder: BTreeMap::new(),
            next_batch_id: 0,
            total_batches,
            workers,
        }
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
