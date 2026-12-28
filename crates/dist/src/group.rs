//! Backend-neutral [`ProcessGroup`] collective communication contract with
//! [`SingleProcessGroup`] and deadlock-safe multi-threaded [`InProcessMockProcessGroup`]
//! (`clade:DES-545` §5.3, `clade:PLAN-125` PR-8.1).
#![forbid(unsafe_code)]

use std::sync::{Arc, Condvar, Mutex};

use tensa_core::DType;
use tensa_nn::Parameter;
use tensa_tensor::{PrimBackend, Tensor};

use crate::error::{DistError, Result};

/// Elementwise collective reduction operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    /// Elementwise sum across all ranks.
    Sum,
    /// Elementwise arithmetic mean across all ranks (`sum / world_size`).
    Avg,
    /// Elementwise minimum across all ranks (propagates `NaN`).
    Min,
    /// Elementwise maximum across all ranks (propagates `NaN`).
    Max,
}

/// Collective communication primitive interface implemented by single-process, in-process
/// multi-thread mock (for local CPU/Metal CI), and NVIDIA NCCL multi-GPU process groups.
pub trait ProcessGroup: Send + Sync + std::fmt::Debug {
    /// Zero-based rank of this participant (`0..world_size`).
    fn rank(&self) -> usize;

    /// Total number of participants in the process group (`>= 1`).
    fn world_size(&self) -> usize;

    /// Performs an in-place collective reduction over `buf` across all ranks.
    ///
    /// # Errors
    /// Returns [`DistError::CollectiveMismatch`] if buffer lengths or op kinds differ across ranks.
    fn all_reduce_f32(&self, buf: &mut [f32], op: ReduceOp) -> Result<()>;

    /// Broadcasts `buf` from `root` to all ranks in-place.
    ///
    /// # Errors
    /// Returns [`DistError::InvalidConfig`] if `root >= world_size`, or
    /// [`DistError::CollectiveMismatch`] on length mismatch.
    fn broadcast_f32(&self, buf: &mut [f32], root: usize) -> Result<()>;

    /// Reduces `send_buf` across all ranks (`send_buf.len() == recv_len * world_size`) and writes
    /// rank `self.rank()`'s reduced shard into `recv_buf` (`recv_buf.len() == recv_len`).
    ///
    /// # Errors
    /// Propagates length or collective errors.
    fn reduce_scatter_f32(
        &self,
        send_buf: &[f32],
        recv_buf: &mut [f32],
        op: ReduceOp,
    ) -> Result<()>;

    /// Gathers each rank's `send_buf` (`send_len` elements) into `recv_buf`
    /// (`send_len * world_size` elements) in rank order.
    ///
    /// # Errors
    /// Propagates length or collective errors.
    fn all_gather_f32(&self, send_buf: &[f32], recv_buf: &mut [f32]) -> Result<()>;

    /// Blocks until every rank in the process group reaches this barrier.
    ///
    /// # Errors
    /// Propagates synchronization errors.
    fn barrier(&self) -> Result<()>;
}

/// Shared parameter broadcast helper (DRY for [`crate::BucketedDdp`] and [`crate::ZeroAdamW`]).
/// Validates `root < group.world_size()` unconditionally even when `world_size == 1` or
/// `params.is_empty()`.
pub(crate) fn broadcast_params<B: PrimBackend>(
    group: &dyn ProcessGroup,
    params: &[Parameter<B>],
    root: usize,
) -> Result<()> {
    if root >= group.world_size() {
        return Err(DistError::InvalidConfig(format!(
            "broadcast root {root} >= world_size {}",
            group.world_size()
        )));
    }
    if group.world_size() <= 1 {
        return Ok(());
    }
    for p in params {
        let t = p.data();
        let orig_dtype = t.dtype();
        let mut host = t.to_vec_f32()?;
        group.broadcast_f32(&mut host, root)?;
        let mut synced = Tensor::from_slice_f32(t.device(), &host, t.shape().clone())?;
        if orig_dtype != DType::F32 {
            synced = synced.to_dtype(orig_dtype)?;
        }
        p.set_data(synced);
    }
    Ok(())
}

/// Zero-overhead single-rank [`ProcessGroup`] (`world_size == 1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SingleProcessGroup;

impl ProcessGroup for SingleProcessGroup {
    fn rank(&self) -> usize {
        0
    }

    fn world_size(&self) -> usize {
        1
    }

    fn all_reduce_f32(&self, _buf: &mut [f32], _op: ReduceOp) -> Result<()> {
        Ok(())
    }

    fn broadcast_f32(&self, _buf: &mut [f32], root: usize) -> Result<()> {
        if root != 0 {
            return Err(DistError::InvalidConfig(format!(
                "SingleProcessGroup root {root} != 0"
            )));
        }
        Ok(())
    }

    fn reduce_scatter_f32(
        &self,
        send_buf: &[f32],
        recv_buf: &mut [f32],
        _op: ReduceOp,
    ) -> Result<()> {
        if send_buf.len() != recv_buf.len() {
            return Err(DistError::CollectiveMismatch(format!(
                "SingleProcessGroup reduce_scatter send len {} != recv len {}",
                send_buf.len(),
                recv_buf.len()
            )));
        }
        recv_buf.copy_from_slice(send_buf);
        Ok(())
    }

    fn all_gather_f32(&self, send_buf: &[f32], recv_buf: &mut [f32]) -> Result<()> {
        if send_buf.len() != recv_buf.len() {
            return Err(DistError::CollectiveMismatch(format!(
                "SingleProcessGroup all_gather send len {} != recv len {}",
                send_buf.len(),
                recv_buf.len()
            )));
        }
        recv_buf.copy_from_slice(send_buf);
        Ok(())
    }

    fn barrier(&self) -> Result<()> {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CollectiveTag {
    AllReduce(ReduceOp),
    Broadcast(usize),
    ReduceScatter(ReduceOp),
    AllGather,
    Barrier,
}

#[derive(Debug)]
struct RendezvousState {
    world_size: usize,
    generation: u64,
    active_tag: Option<CollectiveTag>,
    arrived: Vec<bool>,
    arrived_count: usize,
    exited_count: usize,
    /// Set to `true` once all ranks have arrived for `generation` and may read `slots`.
    phase_ready: bool,
    slots: Vec<Vec<f32>>,
    poisoned: Option<String>,
}

#[derive(Debug)]
struct MockWorldState {
    world_size: usize,
    state: Mutex<RendezvousState>,
    cv: Condvar,
}

impl MockWorldState {
    fn poison_and_wake(&self, reason: String) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.poisoned.is_none() {
            st.poisoned = Some(reason);
        }
        self.cv.notify_all();
    }

    /// Two-phase deadlock-safe rendezvous: verifies collective tag match, rejects duplicate
    /// concurrent arrival from the same rank, propagates poison on any peer error/panic, and
    /// runs `read_fn` against the synchronized `slots` before releasing the generation.
    fn execute<F>(&self, rank: usize, tag: CollectiveTag, payload: &[f32], read_fn: F) -> Result<()>
    where
        F: FnOnce(&[Vec<f32>]) -> Result<()>,
    {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // Wait if previous generation's readers haven't all exited yet.
        while st.phase_ready && st.poisoned.is_none() {
            st = self
                .cv
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        if let Some(ref msg) = st.poisoned {
            return Err(DistError::CollectiveMismatch(msg.clone()));
        }
        if st.arrived[rank] {
            let msg = format!("concurrent collective call on rank {rank}");
            st.poisoned = Some(msg.clone());
            self.cv.notify_all();
            return Err(DistError::CollectiveMismatch(msg));
        }
        match st.active_tag {
            None => st.active_tag = Some(tag),
            Some(prev) if prev != tag => {
                let msg = format!(
                    "collective tag mismatch on rank {rank}: got {tag:?}, expected {prev:?}"
                );
                st.poisoned = Some(msg.clone());
                self.cv.notify_all();
                return Err(DistError::CollectiveMismatch(msg));
            }
            Some(_) => {}
        }

        let my_gen = st.generation;
        st.slots[rank].clear();
        st.slots[rank].extend_from_slice(payload);
        st.arrived[rank] = true;
        st.arrived_count += 1;

        if st.arrived_count == st.world_size {
            st.phase_ready = true;
            st.exited_count = 0;
            self.cv.notify_all();
        } else {
            while !st.phase_ready && st.generation == my_gen && st.poisoned.is_none() {
                st = self
                    .cv
                    .wait(st)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }

        if let Some(ref msg) = st.poisoned {
            return Err(DistError::CollectiveMismatch(msg.clone()));
        }

        let res = read_fn(&st.slots);
        if let Err(ref e) = res {
            st.poisoned = Some(e.to_string());
            self.cv.notify_all();
            return res;
        }

        st.exited_count += 1;
        if st.exited_count == st.world_size {
            st.generation = st.generation.wrapping_add(1);
            st.active_tag = None;
            st.arrived.fill(false);
            st.arrived_count = 0;
            st.exited_count = 0;
            st.phase_ready = false;
            self.cv.notify_all();
        }
        Ok(())
    }
}

/// Multi-threaded in-process collective [`ProcessGroup`] backed by deadlock-safe
/// `Mutex + Condvar` rendezvous and exact FP64-accumulated reductions (`clade:PLAN-125` PR-8.1).
///
/// Enables deterministic multi-rank DDP / ZeRO-1 / ZeRO-2 numerical equivalence verification on
/// single-GPU macOS / CPU CI hosts without requiring physical multi-GPU NCCL hardware.
#[derive(Debug, Clone)]
pub struct InProcessMockProcessGroup {
    rank: usize,
    shared: Arc<MockWorldState>,
}

impl InProcessMockProcessGroup {
    /// Creates `world_size` connected [`InProcessMockProcessGroup`] handles (`rank =
    /// 0..world_size`).
    ///
    /// # Errors
    /// Returns [`DistError::InvalidConfig`] if `world_size == 0`.
    pub fn spawn_world(world_size: usize) -> Result<Vec<Arc<Self>>> {
        if world_size == 0 {
            return Err(DistError::InvalidConfig(
                "world_size must be >= 1".to_owned(),
            ));
        }
        let shared = Arc::new(MockWorldState {
            world_size,
            state: Mutex::new(RendezvousState {
                world_size,
                generation: 0,
                active_tag: None,
                arrived: vec![false; world_size],
                arrived_count: 0,
                exited_count: 0,
                phase_ready: false,
                slots: vec![Vec::new(); world_size],
                poisoned: None,
            }),
            cv: Condvar::new(),
        });
        Ok((0..world_size)
            .map(|rank| {
                Arc::new(Self {
                    rank,
                    shared: Arc::clone(&shared),
                })
            })
            .collect())
    }
}

fn reduce_elem(vals: &[&[f32]], idx: usize, op: ReduceOp) -> f32 {
    match op {
        ReduceOp::Sum => vals.iter().map(|v| f64::from(v[idx])).sum::<f64>() as f32,
        ReduceOp::Avg => {
            let sum: f64 = vals.iter().map(|v| f64::from(v[idx])).sum();
            (sum / (vals.len() as f64)) as f32
        }
        ReduceOp::Min => {
            let mut acc = vals[0][idx];
            for v in &vals[1..] {
                let x = v[idx];
                if acc.is_nan() || x.is_nan() {
                    return f32::NAN;
                }
                if x < acc {
                    acc = x;
                }
            }
            acc
        }
        ReduceOp::Max => {
            let mut acc = vals[0][idx];
            for v in &vals[1..] {
                let x = v[idx];
                if acc.is_nan() || x.is_nan() {
                    return f32::NAN;
                }
                if x > acc {
                    acc = x;
                }
            }
            acc
        }
    }
}

impl ProcessGroup for InProcessMockProcessGroup {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.shared.world_size
    }

    fn all_reduce_f32(&self, buf: &mut [f32], op: ReduceOp) -> Result<()> {
        let len = buf.len();
        let payload = buf.to_vec();
        self.shared
            .execute(self.rank, CollectiveTag::AllReduce(op), &payload, |slots| {
                if slots.iter().any(|s| s.len() != len) {
                    return Err(DistError::CollectiveMismatch(format!(
                        "rank {} all_reduce len {} mismatched peers",
                        self.rank, len
                    )));
                }
                let slices: Vec<&[f32]> = slots.iter().map(Vec::as_slice).collect();
                for (i, dst) in buf.iter_mut().enumerate() {
                    *dst = reduce_elem(&slices, i, op);
                }
                Ok(())
            })
    }

    fn broadcast_f32(&self, buf: &mut [f32], root: usize) -> Result<()> {
        if root >= self.shared.world_size {
            let msg = format!(
                "broadcast root {root} >= world_size {}",
                self.shared.world_size
            );
            self.shared.poison_and_wake(msg.clone());
            return Err(DistError::InvalidConfig(msg));
        }
        let payload = if self.rank == root {
            buf.to_vec()
        } else {
            Vec::new()
        };
        self.shared.execute(
            self.rank,
            CollectiveTag::Broadcast(root),
            &payload,
            |slots| {
                let src = &slots[root];
                if src.len() != buf.len() {
                    return Err(DistError::CollectiveMismatch(format!(
                        "rank {} broadcast len {} != root len {}",
                        self.rank,
                        buf.len(),
                        src.len()
                    )));
                }
                buf.copy_from_slice(src);
                Ok(())
            },
        )
    }

    fn reduce_scatter_f32(
        &self,
        send_buf: &[f32],
        recv_buf: &mut [f32],
        op: ReduceOp,
    ) -> Result<()> {
        let expected_send = recv_buf
            .len()
            .checked_mul(self.shared.world_size)
            .ok_or_else(|| {
                DistError::CollectiveMismatch("reduce_scatter length overflow".to_owned())
            })?;
        if send_buf.len() != expected_send {
            let msg = format!(
                "rank {} reduce_scatter send len {} != recv_len({}) * world_size({})",
                self.rank,
                send_buf.len(),
                recv_buf.len(),
                self.shared.world_size
            );
            self.shared.poison_and_wake(msg.clone());
            return Err(DistError::CollectiveMismatch(msg));
        }
        self.shared.execute(
            self.rank,
            CollectiveTag::ReduceScatter(op),
            send_buf,
            |slots| {
                if slots.iter().any(|s| s.len() != expected_send) {
                    return Err(DistError::CollectiveMismatch(
                        "reduce_scatter send_buf length mismatch across ranks".to_owned(),
                    ));
                }
                let slices: Vec<&[f32]> = slots.iter().map(Vec::as_slice).collect();
                let start = self.rank * recv_buf.len();
                for (i, dst) in recv_buf.iter_mut().enumerate() {
                    *dst = reduce_elem(&slices, start + i, op);
                }
                Ok(())
            },
        )
    }

    fn all_gather_f32(&self, send_buf: &[f32], recv_buf: &mut [f32]) -> Result<()> {
        let expected_recv = send_buf
            .len()
            .checked_mul(self.shared.world_size)
            .ok_or_else(|| {
                DistError::CollectiveMismatch("all_gather length overflow".to_owned())
            })?;
        if recv_buf.len() != expected_recv {
            let msg = format!(
                "rank {} all_gather recv len {} != send_len({}) * world_size({})",
                self.rank,
                recv_buf.len(),
                send_buf.len(),
                self.shared.world_size
            );
            self.shared.poison_and_wake(msg.clone());
            return Err(DistError::CollectiveMismatch(msg));
        }
        self.shared
            .execute(self.rank, CollectiveTag::AllGather, send_buf, |slots| {
                let shard_len = send_buf.len();
                if slots.iter().any(|s| s.len() != shard_len) {
                    return Err(DistError::CollectiveMismatch(
                        "all_gather send_buf length mismatch across ranks".to_owned(),
                    ));
                }
                for (r, s) in slots.iter().enumerate() {
                    let off = r * shard_len;
                    recv_buf[off..off + shard_len].copy_from_slice(s);
                }
                Ok(())
            })
    }

    fn barrier(&self) -> Result<()> {
        self.shared
            .execute(self.rank, CollectiveTag::Barrier, &[], |_| Ok(()))
    }
}
