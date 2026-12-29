//! Direct `IOSurface` zero-copy heterogeneous prefill (`Metal GPU RoutedMoE+Core || Direct ANE
//! Dense`) for 40-layer Qwen4-35B-A3B on Apple Silicon (`clade:DES-439`).
//!
//! Architecture ("3D Balanced Split"):
//! - **Direct ANE (`8` resident handles for all 40 layers, zero 120-handle TLB thrashing)**:
//!   - `gdn_attn[3]` (`30` GDN layers, `10` procs/handle): `attn_hc + gdn.in_proj`
//!   - `qsa_attn[1]` (`10` QSA layers, `10` procs/handle): `attn_hc + qsa.in_proj`
//!   - `mlp_pre[4]` (`40` layers, `10` procs/handle): `out_proj + mlp_hc + lossless FP16
//!     shared_expert`
//! - **Metal GPU**:
//!   - Stateful sequence mixers (`gdn_core` with exact FP32/compact state & `qsa`
//!     dense/sparse/paged KV),
//!   - Native 256-expert grouped 4-bit `Routed MoE` + fused `f16_t_join_top8_hc_inject`.
//! - **Zero-copy `IOSurface` <-> `MTLBuffer` handoff**:
//!   - 3-slot [`DirectZeroCopySurface`] buffers (`IOSurfaceGetBaseAddress == MTLBuffer.contents`)
//!     keep active transfers (`2–20 MiB`) inside SLC with zero CPU `memcpy` and `< 0.3%` DRAM
//!     contention, wired into `MTLResidencySet` with eager startup page-in.
//! - **Automatic compatibility & simplified startup**:
//!   - `AnePrefillPolicy::Auto` (default) activates lossless `FP16` automatically on M1–M4 Macs
//!     with `>= 36 GiB` working set (`Int8` at `24..36 GiB`), skips on M5+ NAX GPUs / smaller RAM /
//!     Intel Macs / non-40L checkpoints, and gracefully falls back to native Metal if ANE is
//!     unavailable.

mod gpu_ops;
mod kernels;
mod mil_graphs;
mod pipeline;

use std::{
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use tensa_ane::{
    DirectClient, DirectModel, DirectRequest, DirectZeroCopySurface, merge_mil_text_program,
};
use tensa_metal::{MetalBuffer, MetalContext};
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, EmbedParams, Placement, SafetensorsRepo,
};

use self::{
    kernels::{HeteroPipelines, Moe1024Scratch},
    mil_graphs::{build_attn_pre_func, build_mlp_pre_func, checkpoint_fingerprint},
};
use crate::{
    core::AnePrefillPolicy,
    engine::{
        EngineError, LayerCache, ModelCache, Result, TextConfig,
        model::{Layer, Mixer, MoeRoutedWeights, Qwen4Model},
    },
};

const S: usize = 512;
const SUPER_MOE_S: usize = 2 * S;
const D: usize = 2048;
const H: usize = 512;
const HC: usize = 4;
const HD: usize = HC * D;
const LOW: usize = 256;
const V: usize = 4096;
const GDN_IN_OC: usize = 12352;
const QSA_IN_OC: usize = 9856;
const QSA_IDX_OC: usize = 640;
const ATTN_OUT_GDN_CH: usize = HC + GDN_IN_OC;
const ATTN_OUT_QSA_CH: usize = HC + QSA_IN_OC;
const MLP_IN_CH: usize = HD + HC + V;
const MLP_OUT_CH: usize = HD + HC + D + D;
const PROCS_PER_HANDLE: usize = 10;
/// Maximum ANE spatial units processed per layer-major super-window (`8 * 512 = 4,096` tokens in
/// `S=512` mode; `8 * 1,024 = 8,192` tokens in default `S=1024` mode).
const HETERO_WINDOW_UNITS: usize = 8;

const GIB: u64 = 1024 * 1024 * 1024;
/// Minimum recommended GPU working set to auto-select lossless FP16 ANE weights (`~3.56 GB`,
/// e.g. 48–64 GB+ unified memory Macs).
const AUTO_FP16_MIN_WORKING_SET: u64 = 36 * GIB;
/// Minimum recommended GPU working set to auto-select Int8 ANE weights (`~1.78 GB`,
/// e.g. 32–36 GB unified memory Macs).
const AUTO_INT8_MIN_WORKING_SET: u64 = 24 * GIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WeightMode {
    /// 100% lossless FP16 weights on ANE (`~3.56 GB`).
    Fp16,
    /// Per-channel INT8 weights on ANE (`~1.78 GB`; shared_expert stays lossless FP16).
    Int8,
}

impl WeightMode {
    const fn tag(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
        }
    }
}

fn effective_policy(policy: AnePrefillPolicy) -> AnePrefillPolicy {
    if policy != AnePrefillPolicy::Auto {
        return policy;
    }
    if let Ok(raw) = std::env::var("TENSA_ANE_PREFILL") {
        match raw.parse::<AnePrefillPolicy>() {
            Ok(parsed) => return parsed,
            Err(err) => {
                tracing::warn!(%err, raw, "ignoring invalid TENSA_ANE_PREFILL; using auto");
            }
        }
    }
    AnePrefillPolicy::Auto
}

fn ane_s_from_env() -> usize {
    match std::env::var("TENSA_ANE_PREFILL_CHUNK")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("512") => S,
        _ => SUPER_MOE_S,
    }
}

struct RuntimeState {
    client: DirectClient,
    attn_in: Vec<DirectZeroCopySurface>,
    attn_out_gdn: Vec<DirectZeroCopySurface>,
    attn_out_qsa: Vec<DirectZeroCopySurface>,
    mlp_in: Vec<DirectZeroCopySurface>,
    mlp_out: Vec<DirectZeroCopySurface>,
    moe1024: Moe1024Scratch,
    h_window: Vec<MetalBuffer>,
    /// Per-layer pre-mapped `_ANERequest`s for `attn_pre` (`3` slots at `S=1024`, `6` at `S=512`).
    attn_reqs: Vec<Vec<DirectRequest>>,
    /// Per-layer pre-mapped `_ANERequest`s for `mlp_pre` (`3` slots at `S=1024`, `6` at `S=512`).
    mlp_reqs: Vec<Vec<DirectRequest>>,
    /// Keep compiled resident models alive for the lifetime of `attn_reqs` / `mlp_reqs`.
    _models: Vec<DirectModel>,
}

fn alloc_zc_slots(
    ctx: &MetalContext,
    num_slots: usize,
    elems: usize,
) -> Result<Vec<DirectZeroCopySurface>> {
    let mut v = Vec::with_capacity(num_slots);
    for _ in 0..num_slots {
        v.push(DirectZeroCopySurface::new_f16(ctx, elems).map_err(EngineError::InvalidInput)?);
    }
    Ok(v)
}

fn map_proc_slots(
    model: &DirectModel,
    proc_idx: usize,
    ins: &[DirectZeroCopySurface],
    outs: &[DirectZeroCopySurface],
) -> Result<Vec<DirectRequest>> {
    let mut v = Vec::with_capacity(ins.len());
    for (inp, out) in ins.iter().zip(outs) {
        v.push(
            model
                .map_proc(proc_idx, inp.surface(), out.surface())
                .map_err(EngineError::InvalidInput)?,
        );
    }
    Ok(v)
}

impl std::fmt::Debug for RuntimeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeState")
            .field("layers", &self.attn_reqs.len())
            .field("handles", &self._models.len())
            .finish_non_exhaustive()
    }
}

/// Resident 40-layer Direct `IOSurface` zero-copy heterogeneous prefill engine.
#[derive(Debug)]
pub(crate) struct HeteroAne {
    mode: WeightMode,
    ane_s: usize,
    is_qsa: Vec<bool>,
    pipes: HeteroPipelines,
    state: Mutex<RuntimeState>,
    chunks_completed: AtomicUsize,
    _residency: Option<tensa_metal::MetalResidencySet>,
}

impl HeteroAne {
    /// Resolves the active ANE weight precision (`Fp16` / `Int8`) or `None` based on
    /// [`AnePrefillPolicy`] (`auto` | `fp16` | `int8` | `off`), device capabilities (M1–M4 vs
    /// M5+ NAX), unified memory headroom, model geometry, and live `AppleNeuralEngine.framework`
    /// availability.
    pub(crate) fn resolve_mode(
        policy: AnePrefillPolicy,
        ctx: &MetalContext,
        tc: &TextConfig,
        has_runtime_blocker: bool,
    ) -> Option<WeightMode> {
        let eff = effective_policy(policy);
        if eff == AnePrefillPolicy::Off {
            return None;
        }
        let shape_ok = tc.hidden_size == D as u32
            && tc.hc_count == HC as u32
            && tc.hc_lowrank_dim == LOW as u32
            && tc.shared_expert_intermediate_size == H as u32
            && tc.num_experts_per_tok == 8
            && tc.num_hidden_layers == 40;
        if !shape_ok {
            if eff != AnePrefillPolicy::Auto {
                tracing::warn!(
                    policy = %eff,
                    layers = tc.num_hidden_layers,
                    hidden_size = tc.hidden_size,
                    "ANE prefill skipped: checkpoint geometry is not 40-layer Qwen4-35B-A3B"
                );
            }
            return None;
        }
        if !DirectClient::is_available() {
            if eff != AnePrefillPolicy::Auto {
                tracing::warn!(
                    policy = %eff,
                    "ANE prefill unavailable on this host; falling back to native Metal"
                );
            }
            return None;
        }
        match eff {
            AnePrefillPolicy::Off => None,
            AnePrefillPolicy::Fp16 => Some(WeightMode::Fp16),
            AnePrefillPolicy::Int8 => Some(WeightMode::Int8),
            AnePrefillPolicy::Auto => {
                if has_runtime_blocker || ctx.caps().has_matrix_units {
                    return None;
                }
                let ws = ctx.recommended_max_working_set_bytes();
                if ws >= AUTO_FP16_MIN_WORKING_SET {
                    Some(WeightMode::Fp16)
                } else if ws >= AUTO_INT8_MIN_WORKING_SET {
                    Some(WeightMode::Int8)
                } else {
                    None
                }
            }
        }
    }

    /// Loads or compiles all 8 resident ANE handles across 2 worker threads without requiring
    /// loaded Metal `layers`, enabling 100% overlap with 40-layer Metal weight loading.
    pub(crate) fn load_parallel(
        ctx: &MetalContext,
        repo: &SafetensorsRepo,
        root_pfx: &str,
        fold_one: bool,
        tc: &TextConfig,
        mode: WeightMode,
    ) -> Option<Self> {
        let cache_root = std::env::var_os("TENSA_ANE_CACHE")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .map(|h| h.join(".cache/tensa/optimized/ane-hetero-v1"))
            })?;
        match Self::try_load(ctx, repo, root_pfx, fold_one, tc, mode, &cache_root) {
            Ok(engine) => Some(engine),
            Err(err) => {
                tracing::warn!(%err, "ANE hetero prefill unavailable; falling back to native Metal");
                None
            }
        }
    }

    /// Verifies loaded Metal layers match the compiled ANE `in_proj` channel widths and mixer
    /// layout.
    pub(crate) fn validate_layers(&self, layers: &[Layer<MetalContext>]) -> Result<()> {
        if layers.len() != self.is_qsa.len() {
            return Err(EngineError::InvalidConfig(format!(
                "hetero ANE layer count {} != {}",
                layers.len(),
                self.is_qsa.len()
            )));
        }
        for (li, layer) in layers.iter().enumerate() {
            match (&layer.mixer, self.is_qsa[li]) {
                (Mixer::Gdn(g), false) => {
                    if g.in_proj.out_dim() as usize != GDN_IN_OC {
                        return Err(EngineError::InvalidConfig(format!(
                            "GDN L{li} in_proj out_dim {} != {GDN_IN_OC}",
                            g.in_proj.out_dim()
                        )));
                    }
                }
                (Mixer::Qsa(q), true) => {
                    if q.in_proj.out_dim() as usize != QSA_IN_OC {
                        return Err(EngineError::InvalidConfig(format!(
                            "QSA L{li} in_proj out_dim {} != {QSA_IN_OC}",
                            q.in_proj.out_dim()
                        )));
                    }
                }
                _ => {
                    return Err(EngineError::InvalidConfig(format!(
                        "hetero ANE mixer mismatch at layer {li}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Eager startup page-in: completes `MTLResidencySet` wiring for all model weights and hetero
    /// zero-copy buffers, faults all `~495 MiB` demand-zero hetero surfaces at 400 GB/s, and
    /// wakes/pages in all 8 resident ANE handles so request #1 runs at full speed immediately.
    pub(crate) fn warmup_page_in(&self, model: &Qwen4Model<MetalContext>) -> Result<()> {
        let t0 = Instant::now();
        let ctx = model.ctx.as_ref();
        let mut st = self.state.lock().map_err(|_| {
            EngineError::InvalidInput("HeteroAne runtime state mutex poisoned".to_owned())
        })?;

        let mut id_buf = ctx.alloc_buffer(4, Placement::Host)?;
        id_buf.write_slice(&[0i32])?;
        let sink = st.moe1024.offsets.slice(0, 4)?;
        let mut b = ctx.begin_concurrent_batch(true)?;
        model.pipes.embedding_tile(
            &mut b,
            id_buf.view(),
            model.embed.w_q.view(),
            model.embed.scales.view(),
            model.embed.biases.view(),
            st.moe1024.mixed.slice(0, HD * 2)?,
            EmbedParams {
                s: 1,
                d: D as u32,
                hc: HC as u32,
                bits: model.embed.bits,
                g: model.embed.group_size,
            },
        )?;
        self.pipes
            .encode_page_in_buf(&mut b, &model.embed.w_q, sink)?;
        for layer in &model.layers {
            self.pipes
                .encode_page_in_buf(&mut b, &layer.mlp.gate_w, sink)?;
            if let MoeRoutedWeights::Raw {
                switch_gate_w,
                switch_gate_s,
                switch_gate_b,
                switch_up_w,
                switch_up_s,
                switch_up_b,
                switch_down_w,
                switch_down_s,
                switch_down_b,
            } = &layer.mlp.routed
            {
                for buf in [
                    switch_gate_w,
                    switch_gate_s,
                    switch_gate_b,
                    switch_up_w,
                    switch_up_s,
                    switch_up_b,
                    switch_down_w,
                    switch_down_s,
                    switch_down_b,
                ] {
                    self.pipes.encode_page_in_buf(&mut b, buf, sink)?;
                }
            }
        }
        b.barrier()?;
        for hw in &st.h_window {
            self.pipes
                .encode_zero_bytes(&mut b, hw.view(), hw.len_bytes())?;
        }
        for zc in st
            .attn_in
            .iter()
            .chain(&st.attn_out_gdn)
            .chain(&st.attn_out_qsa)
            .chain(&st.mlp_in)
            .chain(&st.mlp_out)
        {
            self.pipes
                .encode_zero_bytes(&mut b, zc.metal_view(), zc.metal_buffer().len_bytes())?;
        }
        for buf in [
            &st.moe1024.mixed,
            &st.moe1024.logits,
            &st.moe1024.top_idx,
            &st.moe1024.top_w,
            &st.moe1024.offsets,
            &st.moe1024.sorted_slots,
            &st.moe1024.inter,
            &st.moe1024.expert_out,
        ] {
            self.pipes
                .encode_zero_bytes(&mut b, buf.view(), buf.len_bytes())?;
        }
        b.commit_and_wait()?;
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t_ane = Instant::now();
        let gdn_layers: Vec<usize> = (0..self.is_qsa.len())
            .filter(|&i| !self.is_qsa[i])
            .collect();
        let qsa_layers: Vec<usize> = (0..self.is_qsa.len()).filter(|&i| self.is_qsa[i]).collect();
        let st_ref = &mut *st;
        for chunk in gdn_layers.chunks(PROCS_PER_HANDLE) {
            if let Some(&li) = chunk.first() {
                let _ = st_ref.attn_reqs[li][0]
                    .eval_direct(&mut st_ref.client)
                    .map_err(EngineError::InvalidInput)?;
            }
        }
        if let Some(&li) = qsa_layers.first() {
            let _ = st_ref.attn_reqs[li][0]
                .eval_direct(&mut st_ref.client)
                .map_err(EngineError::InvalidInput)?;
        }
        for li in (0..self.is_qsa.len()).step_by(PROCS_PER_HANDLE) {
            let _ = st_ref.mlp_reqs[li][0]
                .eval_direct(&mut st_ref.client)
                .map_err(EngineError::InvalidInput)?;
        }
        let ane_ms = t_ane.elapsed().as_secs_f64() * 1e3;
        tracing::info!(
            gpu_page_in_ms = format_args!("{gpu_ms:.1}"),
            ane_page_in_ms = format_args!("{ane_ms:.1}"),
            total_ms = format_args!("{:.1}", gpu_ms + ane_ms),
            "completed startup GPU residency + 8-handle ANE page-in"
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn try_load(
        ctx: &MetalContext,
        repo: &SafetensorsRepo,
        root_pfx: &str,
        fold_one: bool,
        tc: &TextConfig,
        mode: WeightMode,
        cache_root: &Path,
    ) -> Result<Self> {
        #[derive(Clone, Copy)]
        enum HandleKind {
            GdnAttn,
            QsaAttn,
            MlpPre,
        }
        struct HandleJob {
            kind: HandleKind,
            key: String,
            layers: Vec<usize>,
        }

        let t0 = Instant::now();
        let pipes = HeteroPipelines::compile(ctx)?;
        let n_layers = tc.num_hidden_layers;
        let is_qsa: Vec<bool> = (0..n_layers).map(|i| tc.is_full_attention(i)).collect();
        let gdn_layers: Vec<usize> = (0..n_layers).filter(|&i| !is_qsa[i]).collect();
        let qsa_layers: Vec<usize> = (0..n_layers).filter(|&i| is_qsa[i]).collect();
        if gdn_layers.len() != 30 || qsa_layers.len() != 10 {
            return Err(EngineError::InvalidConfig(format!(
                "hetero ANE expects 30 GDN + 10 QSA layers, got {} + {}",
                gdn_layers.len(),
                qsa_layers.len()
            )));
        }

        let ane_s = ane_s_from_env();
        let num_slots = if ane_s == SUPER_MOE_S { 3 } else { 6 };
        let fp = checkpoint_fingerprint(repo, root_pfx, fold_one, tc);
        let cache_dir = cache_root.join(format!("hetero-3d-v5-{fp}-{}-s{ane_s}", mode.tag()));
        let eps = tc.rms_norm_eps;

        let attn_in = alloc_zc_slots(ctx, num_slots, HD * ane_s)?;
        let attn_out_gdn = alloc_zc_slots(ctx, num_slots, ATTN_OUT_GDN_CH * ane_s)?;
        let attn_out_qsa = alloc_zc_slots(ctx, num_slots, ATTN_OUT_QSA_CH * ane_s)?;
        let mlp_in = alloc_zc_slots(ctx, num_slots, MLP_IN_CH * ane_s)?;
        let mlp_out = alloc_zc_slots(ctx, num_slots, MLP_OUT_CH * ane_s)?;
        let moe1024 = Moe1024Scratch::alloc(ctx, tc)?;

        let mut jobs: Vec<HandleJob> = Vec::with_capacity(8);
        for (gi, chunk) in gdn_layers.chunks(PROCS_PER_HANDLE).enumerate() {
            jobs.push(HandleJob {
                kind: HandleKind::GdnAttn,
                key: format!("gdn_attn_c{gi}_n{}", chunk.len()),
                layers: chunk.to_vec(),
            });
        }
        jobs.push(HandleJob {
            kind: HandleKind::QsaAttn,
            key: format!("qsa_attn_c0_n{}", qsa_layers.len()),
            layers: qsa_layers,
        });
        let all_layers: Vec<usize> = (0..n_layers).collect();
        for (mi, chunk) in all_layers.chunks(PROCS_PER_HANDLE).enumerate() {
            jobs.push(HandleJob {
                kind: HandleKind::MlpPre,
                key: format!("mlp_pre_c{mi}_n{}", chunk.len()),
                layers: chunk.to_vec(),
            });
        }

        // Load/compile all 8 ANE handles across 2 worker threads: finishes inside Metal's ~8–9 s
        // weight load on warm cache with 0 MB swap, and avoids 4-way ANECompilerService / daemon
        // contention & RAM spikes during cold compile.
        const WORKERS: usize = 2;
        let next_job = AtomicUsize::new(0);
        let results: Mutex<Vec<Option<Result<DirectModel>>>> =
            Mutex::new((0..jobs.len()).map(|_| None).collect());
        let jobs_ref = &jobs;
        let is_qsa_ref = &is_qsa;
        let cache_dir_ref = &cache_dir;
        let results_ref = &results;
        let next_job_ref = &next_job;

        let t_open = Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..WORKERS.min(jobs_ref.len()) {
                scope.spawn(move || {
                    loop {
                        let ji = next_job_ref.fetch_add(1, Ordering::Relaxed);
                        if ji >= jobs_ref.len() {
                            break;
                        }
                        let job = &jobs_ref[ji];
                        let res = DirectModel::open_cached(
                            cache_dir_ref,
                            &job.key,
                            job.layers.len(),
                            || {
                                let mut funcs = Vec::with_capacity(job.layers.len());
                                for (pi, &li) in job.layers.iter().enumerate() {
                                    let pfx = format!("p{pi:02}_");
                                    let f = match job.kind {
                                        HandleKind::GdnAttn => build_attn_pre_func(
                                            repo, root_pfx, li, false, fold_one, eps, mode, ane_s,
                                            &pfx,
                                        )?,
                                        HandleKind::QsaAttn => build_attn_pre_func(
                                            repo, root_pfx, li, true, fold_one, eps, mode, ane_s,
                                            &pfx,
                                        )?,
                                        HandleKind::MlpPre => build_mlp_pre_func(
                                            repo,
                                            root_pfx,
                                            li,
                                            is_qsa_ref[li],
                                            fold_one,
                                            eps,
                                            mode,
                                            ane_s,
                                            &pfx,
                                        )?,
                                    };
                                    funcs.push(f);
                                }
                                merge_mil_text_program(&funcs)
                            },
                        )
                        .map_err(EngineError::InvalidInput);
                        if let Ok(mut guard) = results_ref.lock() {
                            guard[ji] = Some(res);
                        }
                    }
                });
            }
        });

        let open_s = t_open.elapsed().as_secs_f64();
        let t_map = Instant::now();
        let loaded_models: Vec<DirectModel> = results
            .into_inner()
            .map_err(|_| EngineError::InvalidInput("ANE loader mutex poisoned".to_owned()))?
            .into_iter()
            .enumerate()
            .map(|(ji, opt)| {
                opt.ok_or_else(|| {
                    EngineError::InvalidInput(format!("missing ANE handle result for job {ji}"))
                })?
            })
            .collect::<Result<Vec<_>>>()?;

        let mut attn_reqs_opt: Vec<Option<Vec<DirectRequest>>> =
            (0..n_layers).map(|_| None).collect();
        let mut mlp_reqs_opt: Vec<Option<Vec<DirectRequest>>> =
            (0..n_layers).map(|_| None).collect();
        let mut cached_hits = 0usize;
        let mut compile_ms = 0.0f64;
        let mut load_ms = 0.0f64;

        for (job, m) in jobs.iter().zip(&loaded_models) {
            let st = m.stats();
            cached_hits += usize::from(st.cached);
            compile_ms += st.compile_ms;
            load_ms += st.load_ms;
            for (pi, &li) in job.layers.iter().enumerate() {
                match job.kind {
                    HandleKind::GdnAttn => {
                        attn_reqs_opt[li] = Some(map_proc_slots(m, pi, &attn_in, &attn_out_gdn)?);
                    }
                    HandleKind::QsaAttn => {
                        attn_reqs_opt[li] = Some(map_proc_slots(m, pi, &attn_in, &attn_out_qsa)?);
                    }
                    HandleKind::MlpPre => {
                        mlp_reqs_opt[li] = Some(map_proc_slots(m, pi, &mlp_in, &mlp_out)?);
                    }
                }
            }
        }

        let attn_reqs: Vec<Vec<DirectRequest>> = attn_reqs_opt
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| EngineError::InvalidInput("missing attn_pre request".to_owned()))?;
        let mlp_reqs: Vec<Vec<DirectRequest>> = mlp_reqs_opt
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| EngineError::InvalidInput("missing mlp_pre request".to_owned()))?;
        let mut h_window = Vec::with_capacity(HETERO_WINDOW_UNITS);
        for _ in 0..HETERO_WINDOW_UNITS {
            h_window.push(ctx.alloc_buffer(HD * ane_s * 2, Placement::Device)?);
        }
        let client = DirectClient::new().map_err(EngineError::InvalidInput)?;

        // Wire all persistent hetero Metal buffers (zero-copy IOSurfaces, h_window, Moe1024Scratch)
        // into a queue-attached `MTLResidencySet` so first-run submits skip per-buffer
        // IOAccelerator page-table binding.
        let residency = {
            let mut bufs: Vec<&MetalBuffer> =
                Vec::with_capacity(num_slots * 5 + h_window.len() + 8);
            for zc in attn_in
                .iter()
                .chain(&attn_out_gdn)
                .chain(&attn_out_qsa)
                .chain(&mlp_in)
                .chain(&mlp_out)
            {
                bufs.push(zc.metal_buffer());
            }
            for hw in &h_window {
                bufs.push(hw);
            }
            bufs.extend([
                &moe1024.mixed,
                &moe1024.logits,
                &moe1024.top_idx,
                &moe1024.top_w,
                &moe1024.offsets,
                &moe1024.sorted_slots,
                &moe1024.inter,
                &moe1024.expert_out,
            ]);
            ctx.wire_buffers(&bufs).ok()
        };

        let map_s = t_map.elapsed().as_secs_f64();
        tracing::info!(
            mode = mode.tag(),
            ane_s,
            workers = WORKERS,
            handles = loaded_models.len(),
            cached = cached_hits,
            compile_s = format_args!("{:.2}", compile_ms / 1000.0),
            load_ms = format_args!("{:.1}", load_ms),
            open_s = format_args!("{open_s:.2}"),
            map_s = format_args!("{map_s:.2}"),
            total_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            "loaded 40-layer Direct IOSurface zero-copy hetero ANE engine"
        );
        Ok(Self {
            mode,
            ane_s,
            is_qsa,
            pipes,
            state: Mutex::new(RuntimeState {
                client,
                attn_in,
                attn_out_gdn,
                attn_out_qsa,
                mlp_in,
                mlp_out,
                moe1024,
                h_window,
                attn_reqs,
                mlp_reqs,
                _models: loaded_models,
            }),
            chunks_completed: AtomicUsize::new(0),
            _residency: residency,
        })
    }

    /// Number of 512-token chunks accelerated via the 40-layer zero-copy hetero pipeline.
    #[must_use]
    pub(crate) fn chunks_completed(&self) -> usize {
        self.chunks_completed.load(Ordering::Relaxed)
    }

    /// Active ANE weight precision mode tag (`"fp16"` or `"int8"`).
    #[must_use]
    pub(crate) const fn mode_tag(&self) -> &'static str {
        self.mode.tag()
    }

    /// Maximum number of 512-token chunks processed in a single super-window (`8` at `S=512`, `16`
    /// at `S=1024`).
    #[must_use]
    pub(crate) const fn max_window_chunks(&self) -> usize {
        HETERO_WINDOW_UNITS * (self.ane_s / S)
    }

    /// Aligns an available count of full 512-token chunks to the largest eligible super-window
    /// (`3..=8` ANE units).
    #[must_use]
    pub(crate) const fn align_window_chunks(&self, full_avail: usize) -> Option<usize> {
        let sub = self.ane_s / S;
        let units = full_avail / sub;
        let clamped = if units > HETERO_WINDOW_UNITS {
            HETERO_WINDOW_UNITS
        } else {
            units
        };
        if clamped >= 3 {
            Some(clamped * sub)
        } else {
            None
        }
    }

    /// Returns `true` when this window of `w_chunks` full 512-token chunks is eligible for the
    /// 40-layer Direct `IOSurface` zero-copy hetero pipeline.
    pub(crate) fn can_run(
        &self,
        model: &Qwen4Model<MetalContext>,
        cache: &ModelCache<MetalContext>,
        w_chunks: usize,
    ) -> bool {
        let sub = self.ane_s / S;
        let w_units = w_chunks / sub;
        if !w_chunks.is_multiple_of(sub)
            || !(3..=HETERO_WINDOW_UNITS).contains(&w_units)
            || model.lora_adapter.is_some()
            || model.expert_cache.is_some()
            || cache.rope_delta != 0
            || !model.pipes.prefer_grouped_moe(S as u32)
        {
            return false;
        }
        let all_raw_moe = model
            .layers
            .iter()
            .all(|l| matches!(l.mlp.routed, MoeRoutedWeights::Raw { .. }));
        let no_nvme_cold = !cache.layers.iter().any(|lc| {
            matches!(
                lc,
                LayerCache::QsaPagedQ4 {
                    cold_store: Some(_),
                    ..
                }
            )
        });
        all_raw_moe && no_nvme_cold
    }
}
