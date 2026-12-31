//! CUDA Graph replay of recurring command batches (`clade:DES-439` §8).
//!
//! Decode records the same few hundred launches every step, and issuing them one by one costs
//! several microseconds of host time each. [`GraphCache`] recognises a batch whose launch sequence
//! (kernels, grids, blocks, parameter layout and barriers) it has seen before, instantiates it as a
//! CUDA graph on the second sighting, and afterwards replays the executable graph with a single
//! `cuGraphLaunch`, first rewriting only the kernel nodes whose parameter words changed (buffer
//! addresses, positions). Updates apply to future launches only, so graphs still in flight keep the
//! parameters they were launched with.
//!
//! A batch opened with [`tensa_core::BatchOptions::concurrent`] becomes a DAG following
//! Metal's concurrent-encoder contract: launches between two barriers may run in parallel, and
//! every launch after a barrier waits for all launches before it. Other batches become a chain.

use std::{
    collections::{HashMap, VecDeque},
    ffi::c_void,
    fmt,
    hash::{DefaultHasher, Hash, Hasher},
    ops::Range,
    ptr,
    sync::{Arc, Weak},
};

use cudarc::driver::{CudaContext as DriverContext, result, sys};
use tensa_core::{BackendError, Result};

use crate::buffer::Allocation;

/// Batches with fewer launches are cheaper to issue directly.
const MIN_GRAPH_LAUNCHES: usize = 8;
/// Batches with more launches than this are variable-length multi-prompt prefill passes (never
/// fixed-shape decode steps). Looped MoE architectures such as Inkling-2 Mini issue ~1,850
/// launches per `T=1` decode step (48 logical layer visits + MessageGate), so `4_096` keeps
/// parameter-updatable decode CUDA Graphs active while still bounding prefill capture stalls
/// (`clade:RFC-132`, `clade:DES-539`).
const MAX_GRAPH_LAUNCHES: usize = 4_096;
/// Executable graphs kept (least recently used evicted first).
const GRAPH_CAPACITY: usize = 128;
/// Batch signatures remembered after one sighting.
const SEEN_CAPACITY: usize = 256;
/// Maximum total ops (kernel launches + cuBLASLt GEMMs) eligible for stream-captured CUDA graphs.
const MAX_STREAM_GRAPH_OPS: usize = 16_384;
/// Maximum cached stream-captured executable graphs (LRU evicted).
const STREAM_GRAPH_CAPACITY: usize = 128;
/// Maximum `cuBLASLt` child-graph nodes embedded in one parameter-updatable hybrid graph.
/// Larger prefill batches (e.g., 496-BLAS looped-MoE prefills) run far faster eagerly than
/// issuing hundreds of per-op `cuStreamBeginCapture` + `cuGraphAddChildGraphNode` roundtrips.
const MAX_HYBRID_BLAS_OPS: usize = 64;

/// Exact fingerprint of one recorded `cuBLASLt` op for stream-captured graph equality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct BlasOpKey {
    pub(crate) launch_index: usize,
    pub(crate) a_ptr: u64,
    pub(crate) b_ptr: u64,
    pub(crate) a_scale_ptr: u64,
    pub(crate) b_scale_ptr: u64,
    pub(crate) bias_ptr: u64,
    pub(crate) c_ptr: u64,
    pub(crate) layout_tag: u8,
    pub(crate) in_dt_tag: u8,
    pub(crate) out_dt_tag: u8,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) alpha_bits: u32,
    pub(crate) beta_bits: u32,
    pub(crate) extra_hash: u64,
}

/// Exact immutable snapshot of a batch containing `cuBLASLt` ops (or > `MAX_GRAPH_LAUNCHES`
/// launches) eligible for `cuStreamBeginCapture` graph replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StreamBatchKey {
    pub(crate) hash: u64,
    pub(crate) launches: Vec<Launch>,
    pub(crate) param_offsets: Vec<usize>,
    pub(crate) args: Vec<u64>,
    pub(crate) blas_ops: Vec<BlasOpKey>,
    pub(crate) stream_events: Vec<(usize, usize, DagEvent)>,
}

impl StreamBatchKey {
    pub(crate) fn compute_hash(
        launches: &[Launch],
        param_offsets: &[usize],
        args: &[u64],
        blas_ops: &[BlasOpKey],
        stream_events: &[(usize, usize, DagEvent)],
    ) -> u64 {
        let mut h = DefaultHasher::new();
        launches.len().hash(&mut h);
        param_offsets.hash(&mut h);
        args.hash(&mut h);
        for l in launches {
            (
                l.function as usize,
                l.grid,
                l.block,
                l.shared_mem_bytes,
                l.params.clone(),
            )
                .hash(&mut h);
        }
        blas_ops.hash(&mut h);
        stream_events.hash(&mut h);
        h.finish()
    }

    pub(crate) fn matches(
        &self,
        hash: u64,
        launches: &[Launch],
        param_offsets: &[usize],
        args: &[u64],
        blas_ops: &[BlasOpKey],
        stream_events: &[(usize, usize, DagEvent)],
    ) -> bool {
        self.hash == hash
            && self.launches == launches
            && self.param_offsets == param_offsets
            && self.args == args
            && self.blas_ops == blas_ops
            && self.stream_events == stream_events
    }
}

/// Decision returned by [`GraphCache::prepare_stream_graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamGraphAction {
    /// Already replayed on the stream via `cuGraphLaunch`.
    Replayed,
    /// Second exact sighting: caller should wrap eager execution in `cuStreamBeginCapture`.
    CaptureNow,
    /// Issue launches eagerly on the stream.
    RunEager,
}

struct CachedStreamGraph {
    key: StreamBatchKey,
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
}

impl Drop for CachedStreamGraph {
    fn drop(&mut self) {
        // SAFETY: Both handles are owned by this entry and destroyed exactly once.
        #[allow(unsafe_code)]
        unsafe {
            if !self.exec.is_null() {
                let _ = result::graph::exec_destroy(self.exec);
            }
            if !self.graph.is_null() {
                let _ = result::graph::destroy(self.graph);
            }
        }
    }
}

/// Unified recording order interleaving custom kernel launches and `cuBLASLt` GEMMs so
/// parameter-updatable CUDA graphs can embed `cuBLASLt` ops via `cuGraphAddChildGraphNode` while
/// preserving exact concurrent DAG barrier/fork-join semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum OpOrder {
    Kernel(usize),
    CublasLt(usize),
}

/// DAG synchronization event placed between recorded operations (`clade:RFC-129` M1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum DagEvent {
    Barrier,
    BranchBegin,
    BranchNext,
    BranchJoin,
}

/// One recorded kernel launch; its parameters are `param_offsets[params]` words of the batch's
/// argument arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Launch {
    pub(crate) function: sys::CUfunction,
    pub(crate) grid: (u32, u32, u32),
    pub(crate) block: (u32, u32, u32),
    pub(crate) shared_mem_bytes: u32,
    pub(crate) params: Range<usize>,
}

/// A batch ready for submission, borrowed from [`crate::CommandBatch`].
pub(crate) struct Recorded<'a> {
    pub(crate) launches: &'a [Launch],
    /// Word offset of each kernel parameter in `args`.
    pub(crate) param_offsets: &'a [usize],
    /// Kernel parameter words of every launch.
    pub(crate) args: &'a mut [u64],
    /// Unified interleaved order of kernel launches and `cuBLASLt` ops.
    pub(crate) op_order: &'a [OpOrder],
    /// Exact fingerprints of any `cuBLASLt` ops embedded as child graph nodes.
    pub(crate) blas_ops: &'a [BlasOpKey],
    /// Ordered DAG synchronization events `(op_seq_index, event)`.
    pub(crate) dag_events: &'a [(usize, DagEvent)],
    pub(crate) concurrent: bool,
}

impl Recorded<'_> {
    /// Words of launch `launch`'s parameters.
    fn words(&self, launch: &Launch) -> Range<usize> {
        let start = self
            .param_offsets
            .get(launch.params.start)
            .copied()
            .unwrap_or(self.args.len());
        let end = self
            .param_offsets
            .get(launch.params.end)
            .copied()
            .unwrap_or(self.args.len());
        start..end
    }

    /// Signature of everything that shapes the graph (not the mutable kernel parameter values).
    fn key(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.concurrent.hash(&mut h);
        self.dag_events.hash(&mut h);
        self.op_order.hash(&mut h);
        self.blas_ops.hash(&mut h);
        self.param_offsets.hash(&mut h);
        self.args.len().hash(&mut h);
        for l in self.launches {
            (
                l.function as usize,
                l.grid,
                l.block,
                l.shared_mem_bytes,
                l.params.clone(),
            )
                .hash(&mut h);
        }
        h.finish()
    }

    /// Fills `stack` (or `overflow` when a kernel has more than 32 parameters) with one pointer
    /// per parameter of `launch`, into the argument arena, and returns the active slice.
    fn param_ptrs<'b>(
        &mut self,
        launch: &Launch,
        stack: &'b mut [*mut c_void; 32],
        overflow: &'b mut Vec<*mut c_void>,
    ) -> &'b mut [*mut c_void] {
        let base = self.args.as_mut_ptr();
        let offsets = self
            .param_offsets
            .get(launch.params.clone())
            .unwrap_or_default();
        if let Some(slice) = stack.get_mut(..offsets.len()) {
            for (dst, &word) in slice.iter_mut().zip(offsets) {
                // SAFETY: every offset was recorded by `CommandBatch::push_*` and indexes `args`,
                // which is neither moved nor resized while the pointers are in use.
                #[allow(unsafe_code)]
                {
                    *dst = unsafe { base.add(word) }.cast::<c_void>();
                }
            }
            slice
        } else {
            overflow.clear();
            for &word in offsets {
                // SAFETY: see above.
                #[allow(unsafe_code)]
                overflow.push(unsafe { base.add(word) }.cast::<c_void>());
            }
            overflow.as_mut_slice()
        }
    }
}

/// Kernel node parameters for `launch` reading its arguments through `params`.
fn node_params(launch: &Launch, params: &mut [*mut c_void]) -> sys::CUDA_KERNEL_NODE_PARAMS {
    sys::CUDA_KERNEL_NODE_PARAMS {
        func: launch.function,
        gridDimX: launch.grid.0,
        gridDimY: launch.grid.1,
        gridDimZ: launch.grid.2,
        blockDimX: launch.block.0,
        blockDimY: launch.block.1,
        blockDimZ: launch.block.2,
        sharedMemBytes: launch.shared_mem_bytes,
        kernelParams: params.as_mut_ptr(),
        extra: ptr::null_mut(),
        kern: ptr::null_mut(),
        ctx: ptr::null_mut(),
    }
}

fn driver(op: &'static str) -> impl FnOnce(result::DriverError) -> BackendError {
    move |err| BackendError::Execution(format!("{op} failed: {err}"))
}

/// One instantiated batch (custom kernels + optional `cuBLASLt` child graph nodes).
struct CachedGraph {
    key: u64,
    concurrent: bool,
    dag_events: Vec<(usize, DagEvent)>,
    op_order: Vec<OpOrder>,
    blas_ops: Vec<BlasOpKey>,
    param_offsets: Vec<usize>,
    launches: Vec<Launch>,
    /// Parameter words the executable graph currently holds.
    words: Vec<u64>,
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    /// Kernel node of each launch (indexed identically to `launches`).
    nodes: Vec<sys::CUgraphNode>,
}

impl CachedGraph {
    fn matches(&self, rec: &Recorded<'_>) -> bool {
        self.concurrent == rec.concurrent
            && self.words.len() == rec.args.len()
            && self.dag_events == rec.dag_events
            && self.op_order == rec.op_order
            && self.blas_ops == rec.blas_ops
            && self.param_offsets == rec.param_offsets
            && self.launches == rec.launches
    }

    /// Builds and instantiates the graph of `rec`. On failure every created object is destroyed.
    fn build<F>(key: u64, rec: &mut Recorded<'_>, capture_blas: &mut F) -> Result<Self>
    where
        F: FnMut(usize) -> Result<sys::CUgraph>,
    {
        let mut graph: sys::CUgraph = ptr::null_mut();
        // SAFETY: `graph` is a valid out-pointer; the caller bound the context to this thread.
        #[allow(unsafe_code)]
        unsafe { sys::cuGraphCreate(&raw mut graph, 0) }
            .result()
            .map_err(driver("cuGraphCreate"))?;
        let mut cached = Self {
            key,
            concurrent: rec.concurrent,
            dag_events: rec.dag_events.to_vec(),
            op_order: rec.op_order.to_vec(),
            blas_ops: rec.blas_ops.to_vec(),
            param_offsets: rec.param_offsets.to_vec(),
            launches: rec.launches.to_vec(),
            words: rec.args.to_vec(),
            graph,
            exec: ptr::null_mut(),
            nodes: Vec::with_capacity(rec.launches.len()),
        };
        cached.add_nodes(rec, capture_blas)?;
        // SAFETY: `graph` is a complete, valid graph of kernel, child, and empty nodes.
        #[allow(unsafe_code)]
        let exec = unsafe { result::graph::instantiate(graph, sys::CUgraphInstantiate_flags(0)) }
            .map_err(driver("cuGraphInstantiate"))?;
        cached.exec = exec;
        Ok(cached)
    }

    /// Adds one kernel node per custom launch and one child graph node per `cuBLASLt` op, wired as
    /// a chain or as a barrier/fork-join DAG.
    fn add_nodes<F>(&mut self, rec: &mut Recorded<'_>, capture_blas: &mut F) -> Result<()>
    where
        F: FnMut(usize) -> Result<sys::CUgraph>,
    {
        let mut stack_params = [ptr::null_mut::<c_void>(); 32];
        let mut overflow_params: Vec<*mut c_void> = Vec::new();
        // Nodes every op of the current segment depends on, and the segment's own nodes.
        let mut frontier: Vec<sys::CUgraphNode> = Vec::new();
        let mut segment: Vec<sys::CUgraphNode> = Vec::new();
        // Serialize `cuBLASLt` child-graph nodes against one another inside concurrent DAGs
        // because all `cuBLASLt` ops on a context share a single 32 MiB device workspace buffer
        // (`CublasLtFp8::workspace_ptr`). Custom NVRTC kernels still overlap freely with cuBLASLt.
        let mut last_blas_node: Option<sys::CUgraphNode> = None;
        let mut blas_deps: Vec<sys::CUgraphNode> = Vec::new();
        // Stack of active parallel fork/join regions: `(fork_frontier, accumulated_branch_tails)`.
        let mut branch_stack: Vec<(Vec<sys::CUgraphNode>, Vec<sys::CUgraphNode>)> = Vec::new();
        let mut events = rec.dag_events.iter().copied().peekable();
        for (seq_idx, &op) in rec.op_order.iter().enumerate() {
            if self.concurrent {
                while let Some((_, ev)) = events.next_if(|&(at, _)| at <= seq_idx) {
                    match ev {
                        DagEvent::Barrier => {
                            if !segment.is_empty() {
                                frontier = std::mem::take(&mut segment);
                                if frontier.len() > 1 {
                                    // Join the previous segment once instead of adding m * n edges.
                                    frontier = vec![self.add_empty(&frontier)?];
                                }
                            }
                        }
                        DagEvent::BranchBegin => {
                            if !segment.is_empty() {
                                frontier = std::mem::take(&mut segment);
                                if frontier.len() > 1 {
                                    frontier = vec![self.add_empty(&frontier)?];
                                }
                            }
                            branch_stack.push((frontier.clone(), Vec::new()));
                        }
                        DagEvent::BranchNext => {
                            if let Some((fork_f, tails)) = branch_stack.last_mut() {
                                if !segment.is_empty() {
                                    tails.append(&mut segment);
                                } else if !frontier.is_empty() && frontier != *fork_f {
                                    tails.extend_from_slice(&frontier);
                                }
                                frontier.clone_from(fork_f);
                            }
                        }
                        DagEvent::BranchJoin => {
                            if let Some((fork_f, mut tails)) = branch_stack.pop() {
                                if !segment.is_empty() {
                                    tails.append(&mut segment);
                                } else if !frontier.is_empty() && frontier != fork_f {
                                    tails.extend_from_slice(&frontier);
                                }
                                tails.sort_unstable();
                                tails.dedup();
                                frontier = match tails.len() {
                                    0 => fork_f,
                                    1 => tails,
                                    _ => vec![self.add_empty(&tails)?],
                                };
                            }
                        }
                    }
                }
            }

            let node = match op {
                OpOrder::Kernel(launch_idx) => {
                    let launch = &rec.launches[launch_idx];
                    let params = rec.param_ptrs(launch, &mut stack_params, &mut overflow_params);
                    let node_params = node_params(launch, params);
                    let mut n: sys::CUgraphNode = ptr::null_mut();
                    // SAFETY: `self.graph` is live; `frontier` holds nodes of this graph;
                    // `node_params` points at one parameter pointer per kernel argument, each valid
                    // for the call (the driver copies the values).
                    #[allow(unsafe_code)]
                    unsafe {
                        sys::cuGraphAddKernelNode_v2(
                            &raw mut n,
                            self.graph,
                            frontier.as_ptr(),
                            frontier.len(),
                            &raw const node_params,
                        )
                    }
                    .result()
                    .map_err(driver("cuGraphAddKernelNode"))?;
                    self.nodes.push(n);
                    n
                }
                OpOrder::CublasLt(blas_idx) => {
                    let child = capture_blas(blas_idx)?;
                    let mut n: sys::CUgraphNode = ptr::null_mut();
                    let deps: &[sys::CUgraphNode] = if self.concurrent
                        && let Some(prev_blas) = last_blas_node
                        && !frontier.contains(&prev_blas)
                    {
                        blas_deps.clear();
                        blas_deps.extend_from_slice(&frontier);
                        blas_deps.push(prev_blas);
                        &blas_deps
                    } else {
                        &frontier
                    };
                    // SAFETY: `self.graph` and `child` are live graphs; `cuGraphAddChildGraphNode`
                    // deep-copies `child`, so we unconditionally destroy `child` immediately after.
                    #[allow(unsafe_code)]
                    let add_res = unsafe {
                        sys::cuGraphAddChildGraphNode(
                            &raw mut n,
                            self.graph,
                            deps.as_ptr(),
                            deps.len(),
                            child,
                        )
                    }
                    .result()
                    .map_err(driver("cuGraphAddChildGraphNode"));
                    #[allow(unsafe_code)]
                    unsafe {
                        let _ = result::graph::destroy(child);
                    }
                    add_res?;
                    last_blas_node = Some(n);
                    n
                }
            };

            if self.concurrent {
                segment.push(node);
            } else {
                frontier.clear();
                frontier.push(node);
            }
        }
        Ok(())
    }

    fn add_empty(&self, deps: &[sys::CUgraphNode]) -> Result<sys::CUgraphNode> {
        let mut node: sys::CUgraphNode = ptr::null_mut();
        // SAFETY: `self.graph` is live and `deps` holds nodes of it.
        #[allow(unsafe_code)]
        unsafe { sys::cuGraphAddEmptyNode(&raw mut node, self.graph, deps.as_ptr(), deps.len()) }
            .result()
            .map_err(driver("cuGraphAddEmptyNode"))?;
        Ok(node)
    }

    /// Rewrites the nodes whose parameter words differ from `rec`.
    fn update(&mut self, rec: &mut Recorded<'_>) -> Result<usize> {
        if self.words == rec.args {
            return Ok(0);
        }
        let mut stack_params = [ptr::null_mut::<c_void>(); 32];
        let mut overflow_params: Vec<*mut c_void> = Vec::new();
        let mut updated = 0;
        let launches = rec.launches;
        for (launch, &node) in launches.iter().zip(&self.nodes) {
            let words = rec.words(launch);
            let (Some(new), Some(old)) = (rec.args.get(words.clone()), self.words.get_mut(words))
            else {
                continue;
            };
            if new == old {
                continue;
            }
            old.copy_from_slice(new);
            let params = rec.param_ptrs(launch, &mut stack_params, &mut overflow_params);
            let node_params = node_params(launch, params);
            // SAFETY: `node` is the kernel node of `launch` in the graph `self.exec` was
            // instantiated from; only the parameter values change, never the function or shape.
            #[allow(unsafe_code)]
            unsafe {
                sys::cuGraphExecKernelNodeSetParams_v2(self.exec, node, &raw const node_params)
            }
            .result()
            .map_err(driver("cuGraphExecKernelNodeSetParams"))?;
            updated += 1;
        }
        Ok(updated)
    }
}

impl Drop for CachedGraph {
    /// Destroys the executable and template graphs (the owner binds the context first).
    fn drop(&mut self) {
        // SAFETY: both handles are owned by this entry and destroyed exactly once; null handles
        // (a failed build) are skipped. A graph still executing is freed by the driver once it
        // completes. Destruction errors leave nothing to recover.
        #[allow(unsafe_code)]
        unsafe {
            if !self.exec.is_null() {
                let _ = result::graph::exec_destroy(self.exec);
            }
            if !self.graph.is_null() {
                let _ = result::graph::destroy(self.graph);
            }
        }
    }
}

/// Runtime observability counters for [`GraphCache`] (`clade:DES-541` #I1).
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct GraphCacheStats {
    pub(crate) hits: u64,
    pub(crate) captures: u64,
    pub(crate) evictions: u64,
    pub(crate) skipped_too_many: u64,
    pub(crate) stream_hits: u64,
    pub(crate) stream_captures: u64,
}

/// Executable graphs of recently submitted batches, shared by a context and its batches.
pub(crate) struct GraphCache {
    ctx: Arc<DriverContext>,
    enabled: bool,
    stream_capture_enabled: bool,
    log_stats: bool,
    stats: GraphCacheStats,
    seen: VecDeque<u64>,
    hybrid_blocked: VecDeque<u64>,
    /// Least recently used first.
    entries: Vec<CachedGraph>,
    stream_seen: VecDeque<u64>,
    stream_blocked: VecDeque<u64>,
    stream_entries: Vec<CachedStreamGraph>,
}

// SAFETY: the raw driver handles are only used while the cache is borrowed exclusively (it lives
// behind a `Mutex`), with the owning context bound to the calling thread; CUDA driver objects are
// not tied to the thread that created them.
#[allow(unsafe_code)]
unsafe impl Send for GraphCache {}

impl fmt::Debug for GraphCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GraphCache")
            .field("enabled", &self.enabled)
            .field("graphs", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl GraphCache {
    pub(crate) fn new(ctx: Arc<DriverContext>, enabled: bool) -> Self {
        let stream_capture_enabled = enabled
            && std::env::var("TENSA_CUDA_GRAPH_CAPTURE")
                .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"));
        let log_stats = std::env::var("TENSA_CUDA_GRAPH_STATS")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self {
            ctx,
            enabled,
            stream_capture_enabled,
            log_stats,
            stats: GraphCacheStats::default(),
            seen: VecDeque::with_capacity(SEEN_CAPACITY),
            hybrid_blocked: VecDeque::with_capacity(32),
            entries: Vec::with_capacity(GRAPH_CAPACITY),
            stream_seen: VecDeque::with_capacity(64),
            stream_blocked: VecDeque::with_capacity(32),
            stream_entries: Vec::with_capacity(STREAM_GRAPH_CAPACITY),
        }
    }

    /// Checks whether a batch containing `cuBLASLt` ops (or > `MAX_GRAPH_LAUNCHES` launches)
    /// matches a cached stream-captured graph and replays it, or requests capture on the 2nd
    /// exact sighting.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_stream_graph(
        &mut self,
        hash: u64,
        launches: &[Launch],
        param_offsets: &[usize],
        args: &[u64],
        blas_ops: &[BlasOpKey],
        stream_events: &[(usize, usize, DagEvent)],
        stream: sys::CUstream,
    ) -> Result<StreamGraphAction> {
        let total_ops = launches.len().saturating_add(blas_ops.len());
        if !self.stream_capture_enabled
            || !(MIN_GRAPH_LAUNCHES..=MAX_STREAM_GRAPH_OPS).contains(&total_ops)
            || self.stream_blocked.contains(&hash)
        {
            return Ok(StreamGraphAction::RunEager);
        }
        if let Some(index) = self.stream_entries.iter().rposition(|e| {
            e.key
                .matches(hash, launches, param_offsets, args, blas_ops, stream_events)
        }) {
            let entry = self.stream_entries.remove(index);
            // SAFETY: `entry.exec` is live and `stream` belongs to its context.
            #[allow(unsafe_code)]
            let res = unsafe { result::graph::launch(entry.exec, stream) }
                .map_err(driver("cuGraphLaunch"));
            self.stream_entries.push(entry);
            res?;
            self.stats.stream_hits += 1;
            return Ok(StreamGraphAction::Replayed);
        }
        if let Some(pos) = self.stream_seen.iter().position(|&h| h == hash) {
            self.stream_seen.remove(pos);
            return Ok(StreamGraphAction::CaptureNow);
        }
        if self.stream_seen.len() >= 64 {
            self.stream_seen.pop_front();
        }
        self.stream_seen.push_back(hash);
        Ok(StreamGraphAction::RunEager)
    }

    /// Instantiates a newly captured `CUgraph`, launches it on `stream`, and stores it in the LRU.
    pub(crate) fn register_and_launch_stream_graph(
        &mut self,
        key: StreamBatchKey,
        graph: sys::CUgraph,
        stream: sys::CUstream,
    ) -> Result<()> {
        // SAFETY: `graph` is a valid captured CUDA graph owned by the caller.
        #[allow(unsafe_code)]
        let exec =
            match unsafe { result::graph::instantiate(graph, sys::CUgraphInstantiate_flags(0)) } {
                Ok(e) => e,
                Err(err) => {
                    #[allow(unsafe_code)]
                    unsafe {
                        let _ = result::graph::destroy(graph);
                    }
                    return Err(driver("cuGraphInstantiate")(err));
                }
            };
        let entry = CachedStreamGraph { key, graph, exec };
        // SAFETY: `entry.exec` is newly instantiated and `stream` belongs to the active context.
        #[allow(unsafe_code)]
        unsafe { result::graph::launch(entry.exec, stream) }.map_err(driver("cuGraphLaunch"))?;
        if self.stream_entries.len() >= STREAM_GRAPH_CAPACITY {
            drop(self.stream_entries.remove(0));
        }
        tracing::debug!(
            ops = entry.key.launches.len() + entry.key.blas_ops.len(),
            graphs = self.stream_entries.len() + 1,
            "instantiated stream-captured CUDA graph"
        );
        self.stats.stream_captures += 1;
        self.stream_entries.push(entry);
        Ok(())
    }

    pub(crate) fn block_stream_graph(&mut self, hash: u64) {
        if self.stream_blocked.len() >= 32 {
            self.stream_blocked.pop_front();
        }
        if !self.stream_blocked.contains(&hash) {
            self.stream_blocked.push_back(hash);
        }
    }

    /// Launches `rec` on `stream` as a parameter-updatable CUDA graph (including optional
    /// `cuBLASLt` child graph nodes) when it recurs; returns `false` when the caller must fall
    /// back to stream capture or eager submission. The context must be bound to this thread.
    pub(crate) fn launch<F>(
        &mut self,
        rec: &mut Recorded<'_>,
        stream: sys::CUstream,
        mut capture_blas: F,
    ) -> Result<bool>
    where
        F: FnMut(usize) -> Result<sys::CUgraph>,
    {
        let total_ops = rec.op_order.len();
        if !self.enabled || total_ops < MIN_GRAPH_LAUNCHES {
            return Ok(false);
        }
        if total_ops > MAX_GRAPH_LAUNCHES {
            self.stats.skipped_too_many += 1;
            return Ok(false);
        }
        if rec.blas_ops.len() > MAX_HYBRID_BLAS_OPS {
            return Ok(false);
        }
        let key = rec.key();
        if !rec.blas_ops.is_empty() && self.hybrid_blocked.contains(&key) {
            return Ok(false);
        }
        if let Some(index) = self
            .entries
            .iter()
            .rposition(|e| e.key == key && e.matches(rec))
        {
            let mut entry = self.entries.remove(index);
            let launched = entry.update(rec).and_then(|_| Self::replay(&entry, stream));
            self.entries.push(entry);
            self.stats.hits += 1;
            return launched.map(|()| true);
        }
        if let Some(index) = self.seen.iter().position(|&k| k == key) {
            self.seen.remove(index);
            let entry = match CachedGraph::build(key, rec, &mut capture_blas) {
                Ok(entry) => entry,
                Err(err) => {
                    if rec.blas_ops.is_empty() {
                        tracing::warn!(%err, "CUDA graph capture failed; issuing launches directly from now on");
                        self.enabled = false;
                    } else {
                        tracing::warn!(%err, "hybrid cuBLASLt CUDA graph build failed; falling back for this batch signature");
                        if self.hybrid_blocked.len() >= 32 {
                            self.hybrid_blocked.pop_front();
                        }
                        self.hybrid_blocked.push_back(key);
                    }
                    return Ok(false);
                }
            };
            if self.entries.len() >= GRAPH_CAPACITY {
                drop(self.entries.remove(0));
                self.stats.evictions += 1;
            }
            self.stats.captures += 1;
            tracing::debug!(
                launches = rec.launches.len(),
                blas_ops = rec.blas_ops.len(),
                graphs = self.entries.len() + 1,
                "instantiated parameter-updatable CUDA graph"
            );
            Self::replay(&entry, stream)?;
            self.entries.push(entry);
            return Ok(true);
        }
        if self.seen.len() >= SEEN_CAPACITY {
            self.seen.pop_front();
        }
        self.seen.push_back(key);
        Ok(false)
    }

    fn replay(entry: &CachedGraph, stream: sys::CUstream) -> Result<()> {
        // SAFETY: `entry.exec` is a live executable graph and `stream` belongs to its context.
        #[allow(unsafe_code)]
        unsafe { result::graph::launch(entry.exec, stream) }.map_err(driver("cuGraphLaunch"))
    }
}

impl Drop for GraphCache {
    fn drop(&mut self) {
        if self.log_stats {
            tracing::info!(
                hits = self.stats.hits,
                captures = self.stats.captures,
                evictions = self.stats.evictions,
                skipped_too_many = self.stats.skipped_too_many,
                stream_hits = self.stats.stream_hits,
                stream_captures = self.stats.stream_captures,
                "CUDA GraphCacheStats summary"
            );
        }
        if !self.entries.is_empty() || !self.stream_entries.is_empty() {
            // The entries are destroyed right after this; a failed bind leaves nothing better to
            // do.
            let _ = self.ctx.bind_to_thread();
        }
    }
}

struct OwnedStepGraph {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    /// Weak references to Tier 2 `Placement::Host` allocations mutated inside this captured step
    /// graph so each replay marks them `dev_dirty`.
    rw_mirrors: Vec<Weak<Allocation>>,
}

// SAFETY: `CUgraph` / `CUgraphExec` handles belong to `StepGraphPool`'s `DriverContext` and are
// accessed exclusively under a `Mutex` on `CudaContext`.
#[allow(unsafe_code)]
unsafe impl Send for OwnedStepGraph {}

impl Drop for OwnedStepGraph {
    fn drop(&mut self) {
        // SAFETY: Handles are owned by this entry and destroyed exactly once.
        #[allow(unsafe_code)]
        unsafe {
            if !self.exec.is_null() {
                let _ = result::graph::exec_destroy(self.exec);
                self.exec = ptr::null_mut();
            }
            if !self.graph.is_null() {
                let _ = result::graph::destroy(self.graph);
                self.graph = ptr::null_mut();
            }
        }
    }
}

/// Manages explicitly captured whole-step CUDA graphs owned by `tensa-graph::StepRunner`
/// (`clade:DES-545` §2.2, `clade:PLAN-125` PR-6.1).
pub(crate) struct StepGraphPool {
    ctx: Arc<DriverContext>,
    entries: HashMap<u64, OwnedStepGraph>,
    next_id: u64,
    capturing: bool,
}

// SAFETY: Access is serialized behind a `Mutex` on `CudaContext`.
#[allow(unsafe_code)]
unsafe impl Send for StepGraphPool {}

impl fmt::Debug for StepGraphPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepGraphPool")
            .field("active_graphs", &self.entries.len())
            .field("capturing", &self.capturing)
            .finish()
    }
}

impl StepGraphPool {
    pub(crate) fn new(ctx: Arc<DriverContext>) -> Self {
        Self {
            ctx,
            entries: HashMap::new(),
            next_id: 1,
            capturing: false,
        }
    }

    pub(crate) fn begin_capture(&mut self, stream: sys::CUstream) -> Result<()> {
        if self.capturing {
            return Err(BackendError::Execution(
                "nested whole-step CUDA graph capture is not supported".to_owned(),
            ));
        }
        self.ctx
            .bind_to_thread()
            .map_err(driver("cuCtxSetCurrent"))?;
        // SAFETY: `ctx` is bound and `stream` is valid; thread-local capture isolates other host
        // threads while recording the full forward+backward+optimizer step.
        #[allow(unsafe_code)]
        unsafe {
            sys::cuStreamBeginCapture_v2(
                stream,
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        }
        .result()
        .map_err(driver("cuStreamBeginCapture_v2"))?;
        self.capturing = true;
        Ok(())
    }

    pub(crate) fn end_capture(
        &mut self,
        stream: sys::CUstream,
        rw_mirrors: Vec<Weak<Allocation>>,
    ) -> Result<u64> {
        if !self.capturing {
            return Err(BackendError::InvalidArgs {
                kernel: "StepGraphPool::end_capture",
                reason: "no active whole-step CUDA graph capture".to_owned(),
            });
        }
        self.capturing = false;
        self.ctx
            .bind_to_thread()
            .map_err(driver("cuCtxSetCurrent"))?;
        let mut graph: sys::CUgraph = ptr::null_mut();
        // SAFETY: `cuStreamBeginCapture_v2` succeeded earlier on `stream`.
        #[allow(unsafe_code)]
        unsafe { sys::cuStreamEndCapture(stream, &raw mut graph) }
            .result()
            .map_err(driver("cuStreamEndCapture"))?;
        if graph.is_null() {
            return Err(BackendError::Execution(
                "cuStreamEndCapture returned null CUgraph".to_owned(),
            ));
        }
        // SAFETY: `graph` is a valid captured CUDA graph. Pass
        // `CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH` (`1`) so any stream-ordered
        // `cuMemAllocAsync` node captured inside a whole-step graph (e.g. `StepRunner` / PocketPy
        // intermediates) is automatically freed before every subsequent `cuGraphLaunch` instead of
        // failing with `CUDA_ERROR_INVALID_VALUE` on the first replay (`clade:RES-312`).
        #[allow(unsafe_code)]
        let exec = match unsafe {
            result::graph::instantiate(
                graph,
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
        } {
            Ok(e) => e,
            Err(err) => {
                #[allow(unsafe_code)]
                unsafe {
                    let _ = result::graph::destroy(graph);
                }
                return Err(driver("cuGraphInstantiate")(err));
            }
        };
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.entries.insert(
            id,
            OwnedStepGraph {
                graph,
                exec,
                rw_mirrors,
            },
        );
        Ok(id)
    }

    pub(crate) fn abort_capture(&mut self, stream: sys::CUstream) {
        if !self.capturing {
            return;
        }
        self.capturing = false;
        if self.ctx.bind_to_thread().is_ok() {
            let mut graph: sys::CUgraph = ptr::null_mut();
            // SAFETY: Always end an in-progress stream capture and destroy the partial graph so
            // `stream` returns cleanly to normal execution mode.
            #[allow(unsafe_code)]
            unsafe {
                let _ = sys::cuStreamEndCapture(stream, &raw mut graph);
                if !graph.is_null() {
                    let _ = result::graph::destroy(graph);
                }
            }
        }
    }

    pub(crate) fn replay(&self, handle: u64, stream: sys::CUstream) -> Result<()> {
        if self.capturing {
            return Err(BackendError::Execution(
                "cannot replay whole-step CUDA graph while capture is active".to_owned(),
            ));
        }
        let entry = self
            .entries
            .get(&handle)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "StepGraphPool::replay",
                reason: format!("unknown step graph handle {handle}"),
            })?;
        self.ctx
            .bind_to_thread()
            .map_err(driver("cuCtxSetCurrent"))?;
        // SAFETY: `entry.exec` is live and `stream` belongs to `self.ctx`.
        #[allow(unsafe_code)]
        unsafe { result::graph::launch(entry.exec, stream) }.map_err(driver("cuGraphLaunch"))?;
        for weak in &entry.rw_mirrors {
            if let Some(alloc) = weak.upgrade() {
                alloc.mark_device_dirty();
            }
        }
        Ok(())
    }

    pub(crate) fn destroy(&mut self, handle: u64) {
        if self.entries.contains_key(&handle) {
            let _ = self.ctx.bind_to_thread();
            self.entries.remove(&handle);
        }
    }
}

impl Drop for StepGraphPool {
    fn drop(&mut self) {
        if !self.entries.is_empty() {
            let _ = self.ctx.bind_to_thread();
            self.entries.clear();
        }
    }
}
