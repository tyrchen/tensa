//! Deterministic, checkpointable samplers for fault-tolerant single-device training
//! (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Serializable cursor snapshot enabling exact mid-epoch resume after interruption.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SamplerCheckpoint {
    /// Deterministic shuffle seed.
    pub seed: u64,
    /// Current epoch number (`0`-indexed).
    pub epoch: u64,
    /// Number of samples already yielded in the current epoch.
    pub cursor: usize,
}

/// Sample index generator for a [`crate::DataLoader`].
pub trait Sampler: Send + Sync {
    /// Produces the ordered list of dataset indices for the remainder of the current epoch.
    fn indices(&self) -> Vec<usize>;
}

/// Deterministic sequential sampler `0..len`.
#[derive(Debug, Clone, Copy)]
pub struct SequentialSampler {
    len: usize,
    cursor: usize,
}

impl SequentialSampler {
    /// Creates a sequential sampler over `0..len`.
    #[must_use]
    pub const fn new(len: usize) -> Self {
        Self { len, cursor: 0 }
    }

    /// Resumes from sample offset `cursor`.
    #[must_use]
    pub const fn from_cursor(len: usize, cursor: usize) -> Self {
        Self { len, cursor }
    }
}

impl Sampler for SequentialSampler {
    fn indices(&self) -> Vec<usize> {
        (self.cursor.min(self.len)..self.len).collect()
    }
}

/// Seeded SplitMix64 Fisher-Yates shuffle sampler with exact mid-epoch [`SamplerCheckpoint`]
/// resume.
#[derive(Debug, Clone, Copy)]
pub struct DeterministicShuffleSampler {
    len: usize,
    seed: u64,
    epoch: u64,
    cursor: usize,
}

impl DeterministicShuffleSampler {
    /// Creates a seeded shuffle sampler for `len` items at epoch `0`.
    #[must_use]
    pub const fn new(len: usize, seed: u64) -> Self {
        Self {
            len,
            seed,
            epoch: 0,
            cursor: 0,
        }
    }

    /// Sets the epoch (deterministically alters the permutation per epoch).
    #[must_use]
    pub const fn with_epoch(mut self, epoch: u64) -> Self {
        self.epoch = epoch;
        self
    }

    /// Restores a sampler from a saved [`SamplerCheckpoint`].
    #[must_use]
    pub const fn from_checkpoint(len: usize, ckpt: SamplerCheckpoint) -> Self {
        Self {
            len,
            seed: ckpt.seed,
            epoch: ckpt.epoch,
            cursor: ckpt.cursor,
        }
    }

    /// Captures a resumable [`SamplerCheckpoint`] at `cursor`.
    #[must_use]
    pub const fn checkpoint_at(&self, cursor: usize) -> SamplerCheckpoint {
        SamplerCheckpoint {
            seed: self.seed,
            epoch: self.epoch,
            cursor,
        }
    }
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

impl Sampler for DeterministicShuffleSampler {
    fn indices(&self) -> Vec<usize> {
        let mut perm: Vec<usize> = (0..self.len).collect();
        let mut state = self.seed ^ self.epoch.wrapping_mul(0x517C_C1B7_2722_0A95);
        for i in (1..self.len).rev() {
            state = splitmix64(state);
            let j = (state as usize) % (i + 1);
            perm.swap(i, j);
        }
        perm.split_off(self.cursor.min(self.len))
    }
}

/// Batch-level index generator yielding pre-grouped batches (e.g. length-bucketed batches for
/// fixed-shape CUDA Graph capture).
pub trait BatchSampler: Send + Sync {
    /// Returns the ordered sequence of sample-index batches for the remainder of the epoch.
    fn batches(&self) -> Vec<Vec<usize>>;
}

/// Fixed-length-boundary bucketed batch sampler (`clade:DES-545` §4.5, `clade:PLAN-125` PR-7.1).
///
/// Groups samples by sequence length into deterministic buckets (`bucket_boundaries`, e.g.
/// `[128, 256, 512, 1024]`) so every emitted batch stays inside a single fixed token bucket,
/// minimizing padding waste and maximizing whole-step CUDA Graph bucket hit rate (`>= 98%`).
#[derive(Debug, Clone)]
pub struct BucketBatchSampler {
    lengths: Vec<usize>,
    boundaries: Vec<usize>,
    batch_size: usize,
    drop_last: bool,
    seed: u64,
    epoch: u64,
    batch_cursor: usize,
}

impl BucketBatchSampler {
    /// Creates a [`BucketBatchSampler`] partitioning `lengths` into sorted `boundaries` buckets.
    #[must_use]
    pub fn new(
        lengths: Vec<usize>,
        mut boundaries: Vec<usize>,
        batch_size: usize,
        seed: u64,
    ) -> Self {
        boundaries.sort_unstable();
        boundaries.dedup();
        Self {
            lengths,
            boundaries,
            batch_size: batch_size.max(1),
            drop_last: false,
            seed,
            epoch: 0,
            batch_cursor: 0,
        }
    }

    /// Configures whether trailing partial batches in each bucket are dropped.
    #[must_use]
    pub const fn with_drop_last(mut self, drop_last: bool) -> Self {
        self.drop_last = drop_last;
        self
    }

    /// Sets the epoch (deterministically re-shuffles within buckets and across batches).
    #[must_use]
    pub const fn with_epoch(mut self, epoch: u64) -> Self {
        self.epoch = epoch;
        self
    }

    /// Resumes from exact batch offset `batch_cursor` within the current epoch.
    #[must_use]
    pub const fn with_batch_cursor(mut self, batch_cursor: usize) -> Self {
        self.batch_cursor = batch_cursor;
        self
    }

    /// Returns the bucket index (and upper-bound token ceiling if within `boundaries`) for a given
    /// sample length.
    #[must_use]
    pub fn bucket_id_for_len(&self, len: usize) -> usize {
        self.boundaries
            .iter()
            .position(|&b| len <= b)
            .unwrap_or(self.boundaries.len())
    }

    /// Returns the padded token ceiling for a batch's bucket.
    #[must_use]
    pub fn bucket_ceiling_for_batch(&self, batch: &[usize]) -> usize {
        let max_len = batch
            .iter()
            .filter_map(|&idx| self.lengths.get(idx).copied())
            .max()
            .unwrap_or(0);
        let bid = self.bucket_id_for_len(max_len);
        self.boundaries.get(bid).copied().unwrap_or(max_len)
    }

    fn shuffle_vec<T>(items: &mut [T], seed: u64) {
        let mut state = seed;
        for i in (1..items.len()).rev() {
            state = splitmix64(state);
            let j = (state as usize) % (i + 1);
            items.swap(i, j);
        }
    }
}

impl BatchSampler for BucketBatchSampler {
    fn batches(&self) -> Vec<Vec<usize>> {
        let num_buckets = self.boundaries.len() + 1;
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); num_buckets];
        for (idx, &len) in self.lengths.iter().enumerate() {
            let bid = self.bucket_id_for_len(len);
            buckets[bid].push(idx);
        }

        let epoch_salt = self.seed ^ self.epoch.wrapping_mul(0x517C_C1B7_2722_0A95);
        let mut all_batches: Vec<Vec<usize>> = Vec::new();
        for (b_idx, mut bucket) in buckets.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            Self::shuffle_vec(
                &mut bucket,
                epoch_salt ^ (b_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            for chunk in bucket.chunks(self.batch_size) {
                if self.drop_last && chunk.len() < self.batch_size {
                    continue;
                }
                all_batches.push(chunk.to_vec());
            }
        }
        Self::shuffle_vec(&mut all_batches, epoch_salt ^ 0xD1B5_4A32_D192_ED03);
        let skip = self.batch_cursor.min(all_batches.len());
        all_batches.split_off(skip)
    }
}
