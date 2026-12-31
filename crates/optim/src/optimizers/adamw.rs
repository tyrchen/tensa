//! Decoupled Weight-Decay [`AdamW`] (FP32 foreach & zero-sync GPU-resident 8-bit blockwise
//! state) (`clade:DES-504`, `clade:DES-545` §4.3, `clade:PLAN-125` PR-1.2).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{CommandList, DType, DeviceBuffer, PendingWork};
use tensa_nn::StateDict;
use tensa_ops::{OPTIM_Q8_BLOCK_SIZE, OptimAdamWGuardedParams, SharedOptimFusedOps};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{
    Optimizer, ParamGroup, alloc_zero_raw_tensor, decode_step_tensor, encode_step_tensor,
    first_group_device, update_group_lr_scale, validate_state_tensor,
};
use crate::error::{OptimError, Result};

/// 8-bit blockwise quantized moments stored entirely on device (`~3.94x` smaller than FP32):
/// `m_q: I8 [N]`, `m_scales: F32 [ceil(N/256)]`, `v_sqrt_q: U8 [N]`,
/// `v_scales: F32 [ceil(N/256)]`.
#[derive(Debug)]
struct AdamQ8Moment<B: PrimBackend> {
    m_q: Tensor<B>,
    m_scales: Tensor<B>,
    v_sqrt_q: Tensor<B>,
    v_scales: Tensor<B>,
}

#[derive(Debug)]
struct AdamFp32Moment<B: PrimBackend> {
    m: Tensor<B>,
    v: Tensor<B>,
}

/// Device-resident AdamW optimizer moment state (`FP32` or block-256 `Q8`).
#[derive(Debug)]
enum AdamMoment<B: PrimBackend> {
    Fp32(Box<AdamFp32Moment<B>>),
    Q8(Box<AdamQ8Moment<B>>),
}

/// Per-parameter AdamW state combining moment buffers with optional persistent FP32 master weights
/// for reduced-precision (`BF16`/`FP16`) parameters.
#[derive(Debug)]
struct AdamParamState<B: PrimBackend> {
    moment: AdamMoment<B>,
    master: Option<Tensor<B>>,
}

type PreparedParam<B> = (usize, Tensor<B>, Tensor<B>, DType);

/// Decoupled Weight Decay AdamW optimizer supporting both exact FP32 moments and zero-sync
/// GPU-native 8-bit blockwise quantized moments (`quantized_8bit = true`).
#[derive(Debug)]
pub struct AdamW<B: PrimBackend> {
    groups: Vec<ParamGroup<B>>,
    beta1: f32,
    beta2: f32,
    eps: f32,
    quantized_8bit: bool,
    step_count: u64,
    device_step: Option<Tensor<B>>,
    device_step_dirty: bool,
    states: Vec<Vec<Option<AdamParamState<B>>>>,
    fused_ops: Option<Arc<SharedOptimFusedOps<B>>>,
}

impl<B: PrimBackend> AdamW<B> {
    /// Creates an FP32 [`AdamW`] optimizer (`beta1 = 0.9, beta2 = 0.999, eps = 1e-8`).
    #[must_use]
    pub fn new(groups: Vec<ParamGroup<B>>) -> Self {
        let states = groups
            .iter()
            .map(|g| (0..g.params.len()).map(|_| None).collect())
            .collect();
        Self {
            groups,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            quantized_8bit: false,
            step_count: 0,
            device_step: None,
            device_step_dirty: false,
            states,
            fused_ops: None,
        }
    }

    /// Configures `(beta1, beta2)` exponential decay rates.
    #[must_use]
    pub const fn with_betas(mut self, beta1: f32, beta2: f32) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Configures numerical stability `eps`.
    #[must_use]
    pub const fn with_eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// Enables GPU-native 8-bit blockwise quantized optimizer states (`~3.94×` optimizer VRAM
    /// compression, strictly zero D2H host synchronization).
    #[must_use]
    pub const fn with_8bit_state(mut self, enabled: bool) -> Self {
        self.quantized_8bit = enabled;
        self
    }

    /// Current host-synchronized step counter. When guarded zero-sync steps have been executed,
    /// call [`Self::sync_step_count`] (or [`Self::state_dict`]) at logging/checkpoint boundaries.
    #[must_use]
    pub const fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Reads the device-resident step counter back to host (only when dirty after guarded steps).
    ///
    /// # Errors
    /// Propagates device read errors.
    pub fn sync_step_count(&mut self) -> Result<u64> {
        if self.device_step_dirty
            && let Some(ref step_t) = self.device_step
        {
            let mut raw = [0u8; 4];
            step_t.device().backend().read_device_bytes_at(
                step_t.storage().buffer(),
                0,
                &mut raw,
            )?;
            self.step_count = u64::from(u32::from_ne_bytes(raw));
            self.device_step_dirty = false;
        }
        Ok(self.step_count)
    }

    fn ensure_device_step(&mut self, dev: &Device<B>) -> Result<Tensor<B>> {
        if let Some(ref t) = self.device_step {
            return Ok(t.clone());
        }
        let mut pb = dev.allocator().alloc_zeroed(4, dev.placement())?;
        let step_u32 = u32::try_from(self.step_count).unwrap_or(u32::MAX);
        dev.backend()
            .write_device_bytes_at(pb.buffer_mut(), 0, &step_u32.to_ne_bytes())?;
        let t = Tensor::from_storage(
            dev.clone(),
            Arc::new(pb),
            tensa_tensor::Layout::contiguous(vec![1]),
            DType::U32,
        )?;
        self.device_step = Some(t.clone());
        Ok(t)
    }

    fn ensure_fused_ops(&mut self, dev: &Device<B>) -> Result<Arc<SharedOptimFusedOps<B>>> {
        if let Some(ops) = &self.fused_ops {
            return Ok(Arc::clone(ops));
        }
        let ops = Arc::new(dev.backend().load_optim_fused_ops()?);
        self.fused_ops = Some(Arc::clone(&ops));
        Ok(ops)
    }

    fn prepare_param_f32(
        param: &tensa_nn::Parameter<B>,
        state_slot: &mut Option<AdamParamState<B>>,
        quantized_8bit: bool,
    ) -> Result<(Tensor<B>, DType)> {
        let p_data = param.data();
        let orig_dtype = p_data.dtype();

        let p_contig = if orig_dtype == DType::F32 {
            if let Some(st) = state_slot.as_mut() {
                st.master = None;
            }
            let allowed_refs = 1 + param.exclusive_storage_refs();
            if p_data.storage_external_strong_count() > allowed_refs {
                p_data.deep_copy()?
            } else {
                p_data.contiguous()?
            }
        } else {
            let existing = state_slot.as_mut().and_then(|st| st.master.take());
            match existing {
                Some(m) if m.dtype() == DType::F32 && m.dims() == p_data.dims() => {
                    if m.storage_external_strong_count() > 1 {
                        m.deep_copy()?
                    } else {
                        m.contiguous()?
                    }
                }
                _ => p_data.to_dtype(DType::F32)?.contiguous()?,
            }
        };

        if quantized_8bit {
            let needs_init = !matches!(
                state_slot,
                Some(AdamParamState {
                    moment: AdamMoment::Q8(_),
                    ..
                })
            );
            if needs_init {
                let n = p_contig.numel();
                let n_blocks = n.div_ceil(OPTIM_Q8_BLOCK_SIZE).max(1);
                let m_q = alloc_zero_raw_tensor(p_contig.device(), vec![n], DType::I8)?;
                let m_scales =
                    alloc_zero_raw_tensor(p_contig.device(), vec![n_blocks], DType::F32)?;
                let v_sqrt_q = alloc_zero_raw_tensor(p_contig.device(), vec![n], DType::U8)?;
                let v_scales =
                    alloc_zero_raw_tensor(p_contig.device(), vec![n_blocks], DType::F32)?;
                *state_slot = Some(AdamParamState {
                    moment: AdamMoment::Q8(Box::new(AdamQ8Moment {
                        m_q,
                        m_scales,
                        v_sqrt_q,
                        v_scales,
                    })),
                    master: None,
                });
            }
        } else if !matches!(
            state_slot,
            Some(AdamParamState {
                moment: AdamMoment::Fp32(_),
                ..
            })
        ) {
            *state_slot = Some(AdamParamState {
                moment: AdamMoment::Fp32(Box::new(AdamFp32Moment {
                    m: p_contig.zeros_like()?,
                    v: p_contig.zeros_like()?,
                })),
                master: None,
            });
        }

        Ok((p_contig, orig_dtype))
    }

    fn commit_updated_param(
        param: &tensa_nn::Parameter<B>,
        state_slot: &mut Option<AdamParamState<B>>,
        p_contig: Tensor<B>,
        orig_dtype: DType,
    ) -> Result<()> {
        if orig_dtype == DType::F32 {
            param.set_data(p_contig);
        } else {
            let final_p = p_contig.to_dtype(orig_dtype)?;
            if let Some(st) = state_slot.as_mut() {
                st.master = Some(p_contig);
            }
            param.set_data(final_p);
        }
        Ok(())
    }

    fn step_impl(&mut self, ctrl: Option<(&B::Buffer, usize)>) -> Result<()> {
        if let Some(dev) = first_group_device(&self.groups)
            && (self.quantized_8bit || ctrl.is_some())
        {
            let ops = self.ensure_fused_ops(&dev)?;
            let use_device_step = ctrl.as_ref().is_some_and(|(_, numel)| *numel >= 4);
            let (use_ctrl, bc1_inv, bc2_inv, step_buf) = if ctrl.is_some() {
                if use_device_step {
                    let sb = self.ensure_device_step(&dev)?;
                    self.device_step_dirty = true;
                    (2u32, 1.0_f32, 1.0_f32, Some(sb))
                } else {
                    self.sync_step_count()?;
                    self.step_count += 1;
                    let t = self.step_count as i32;
                    let bc1 = 1.0 - self.beta1.powi(t);
                    let bc2 = 1.0 - self.beta2.powi(t);
                    self.device_step = None;
                    (1u32, 1.0 / bc1, 1.0 / bc2, None)
                }
            } else {
                self.sync_step_count()?;
                self.step_count += 1;
                let t = self.step_count as i32;
                let bc1 = 1.0 - self.beta1.powi(t);
                let bc2 = 1.0 - self.beta2.powi(t);
                self.device_step = None;
                (0u32, 1.0 / bc1, 1.0 / bc2, None)
            };

            let dummy_ctrl = if ctrl.is_none() {
                Some(alloc_zero_raw_tensor(&dev, vec![4], DType::U32)?)
            } else {
                None
            };
            let ctrl_view = match ctrl {
                Some((buf, _)) => buf.view(),
                None => dummy_ctrl
                    .as_ref()
                    .ok_or_else(|| OptimError::InvalidConfig("missing ctrl buffer".to_owned()))?
                    .storage()
                    .buffer()
                    .view(),
            };

            // Phase A: prepare contiguous FP32 params/grads and lazily initialize device state.
            let mut prepared_groups: Vec<Vec<PreparedParam<B>>> =
                Vec::with_capacity(self.groups.len());
            for (gi, group) in self.groups.iter().enumerate() {
                let mut items = Vec::with_capacity(group.params.len());
                for (pi, param) in group.params.iter().enumerate() {
                    if !param.requires_grad() {
                        continue;
                    }
                    let Some(grad) = param.grad() else {
                        continue;
                    };
                    let (p_contig, orig_dtype) = Self::prepare_param_f32(
                        param,
                        &mut self.states[gi][pi],
                        self.quantized_8bit,
                    )?;
                    let g_f32 = if grad.dtype() == DType::F32 {
                        grad.contiguous()?
                    } else {
                        grad.to_dtype(DType::F32)?.contiguous()?
                    };
                    items.push((pi, p_contig, g_f32, orig_dtype));
                }
                prepared_groups.push(items);
            }

            // Phase B: flush pending tensor ops once and submit step-advance + all updates in 1
            // command batch (strictly zero D2H host syncs).
            dev.flush()?;
            let backend = dev.backend();
            let mut batch = backend.begin_batch()?;
            if let Some(ref sb) = step_buf {
                ops.advance_adamw_step_guarded_f32(
                    &mut batch,
                    ctrl_view,
                    sb.storage().buffer().view(),
                    self.beta1,
                    self.beta2,
                )?;
                batch.barrier()?;
            }
            for (gi, items) in prepared_groups.iter().enumerate() {
                let lr = self.groups[gi].lr;
                let wd = self.groups[gi].weight_decay;
                for (pi, p_contig, g_f32, _) in items {
                    let count_u32 = u32::try_from(p_contig.numel()).map_err(|_| {
                        OptimError::InvalidConfig(format!(
                            "parameter numel {} exceeds u32::MAX",
                            p_contig.numel()
                        ))
                    })?;
                    let params = OptimAdamWGuardedParams {
                        count: count_u32,
                        lr,
                        beta1: self.beta1,
                        beta2: self.beta2,
                        eps: self.eps,
                        weight_decay: wd,
                        bc1_inv,
                        bc2_inv,
                        use_ctrl,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    match self.states[gi][*pi].as_ref().map(|s| &s.moment) {
                        Some(AdamMoment::Q8(q8)) => {
                            ops.adamw_q8_guarded_f32(
                                &mut batch,
                                p_contig.storage().buffer().view(),
                                g_f32.storage().buffer().view(),
                                q8.m_q.storage().buffer().view(),
                                q8.m_scales.storage().buffer().view(),
                                q8.v_sqrt_q.storage().buffer().view(),
                                q8.v_scales.storage().buffer().view(),
                                ctrl_view,
                                &params,
                            )?;
                        }
                        Some(AdamMoment::Fp32(fp32)) => {
                            ops.adamw_fp32_guarded_f32(
                                &mut batch,
                                p_contig.storage().buffer().view(),
                                g_f32.storage().buffer().view(),
                                fp32.m.storage().buffer().view(),
                                fp32.v.storage().buffer().view(),
                                ctrl_view,
                                &params,
                            )?;
                        }
                        None => {}
                    }
                }
            }
            let pending = batch.commit_async();
            if !(ctrl.is_some() && backend.supports_whole_step_graph()) {
                pending.wait()?;
            }

            for (gi, items) in prepared_groups.into_iter().enumerate() {
                for (pi, p_contig, _, orig_dtype) in items {
                    Self::commit_updated_param(
                        &self.groups[gi].params[pi],
                        &mut self.states[gi][pi],
                        p_contig,
                        orig_dtype,
                    )?;
                }
            }
            return Ok(());
        }

        // Fast-path unguarded FP32 foreach AdamW (`clade:DES-539` §2B/§2C).
        self.sync_step_count()?;
        self.step_count += 1;
        self.device_step = None;
        let t = self.step_count as i32;
        let bc1 = 1.0 - self.beta1.powi(t);
        let bc2 = 1.0 - self.beta2.powi(t);
        for (gi, group) in self.groups.iter().enumerate() {
            let lr = group.lr;
            let wd = group.weight_decay;
            let mut prepared: Vec<(usize, Tensor<B>, Tensor<B>, DType)> =
                Vec::with_capacity(group.params.len());
            for (pi, param) in group.params.iter().enumerate() {
                if !param.requires_grad() {
                    continue;
                }
                let Some(grad) = param.grad() else {
                    continue;
                };
                let (p_contig, orig_dtype) =
                    Self::prepare_param_f32(param, &mut self.states[gi][pi], false)?;
                let g_f32 = if grad.dtype() == DType::F32 {
                    grad
                } else {
                    grad.to_dtype(DType::F32)?
                };
                prepared.push((pi, p_contig, g_f32, orig_dtype));
            }

            {
                let mut foreach_items = Vec::with_capacity(prepared.len());
                for (pi, p_contig, g_f32, _) in &prepared {
                    if let Some(AdamParamState {
                        moment: AdamMoment::Fp32(fp32),
                        ..
                    }) = &self.states[gi][*pi]
                    {
                        foreach_items.push((p_contig, g_f32, &fp32.m, &fp32.v));
                    }
                }
                Tensor::adamw_foreach_inplace(
                    &foreach_items,
                    lr,
                    self.beta1,
                    self.beta2,
                    self.eps,
                    wd,
                    bc1,
                    bc2,
                )?;
            }

            for (pi, p_contig, _, orig_dtype) in prepared {
                Self::commit_updated_param(
                    &group.params[pi],
                    &mut self.states[gi][pi],
                    p_contig,
                    orig_dtype,
                )?;
            }
        }
        Ok(())
    }

    /// Applies one optimizer update guarded by a 2-element `U32` device control tensor
    /// (`[clip_coef_bits, skip_step]`) produced by [`super::clip_grad_norm_device`] with strictly
    /// zero D2H host syncs.
    ///
    /// # Errors
    /// Propagates device execution errors or invalid `ctrl` shape/dtype errors.
    pub fn step_with_guard(&mut self, ctrl: &Tensor<B>) -> Result<()> {
        if ctrl.dtype() != DType::U32 || ctrl.numel() < 2 {
            return Err(OptimError::InvalidConfig(format!(
                "step_with_guard expects U32 ctrl tensor with >= 2 elements, got {:?} {:?}",
                ctrl.dtype(),
                ctrl.dims()
            )));
        }
        if !ctrl.layout().is_zero_offset_contiguous() {
            return Err(OptimError::InvalidConfig(
                "step_with_guard requires a zero-offset contiguous ctrl tensor".to_owned(),
            ));
        }
        self.step_impl(Some((ctrl.storage().buffer(), ctrl.numel())))
    }

    /// Applies one optimizer update guarded directly by an 8- or 16-byte device `ctrl` buffer
    /// (`[clip_coef_bits, skip_step]` or `[clip_coef_bits, skip_step, bc1_inv_bits, bc2_inv_bits]`)
    /// such as [`tensa_graph::DeviceGradScaler::ctrl_buffer`], with zero extra gradient sweeps and
    /// full CUDA Graph stream-capture compatibility (using GPU-resident `device_step` bias
    /// correction whenever `ctrl.len_bytes() >= 16`).
    ///
    /// # Errors
    /// Propagates device buffer validation or execution errors.
    pub fn step_with_guard_buffer(&mut self, ctrl: &B::Buffer) -> Result<()> {
        let numel = ctrl.len_bytes() / 4;
        if numel < 2 {
            return Err(OptimError::InvalidConfig(format!(
                "step_with_guard_buffer expects >= 8 bytes (2 u32), got {} bytes",
                ctrl.len_bytes()
            )));
        }
        self.step_impl(Some((ctrl, numel)))
    }
}

impl<B: PrimBackend> Optimizer<B> for AdamW<B> {
    fn step(&mut self) -> Result<()> {
        self.step_impl(None)
    }

    fn zero_grad(&self) {
        for g in &self.groups {
            for p in &g.params {
                p.zero_grad();
            }
        }
    }

    fn set_lr(&mut self, lr: f32) {
        for g in &mut self.groups {
            g.apply_base_lr(lr);
        }
    }

    fn lr(&self) -> f32 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }

    fn set_group_lr_scale(&mut self, group_idx: usize, scale: f32) -> Result<()> {
        update_group_lr_scale(&mut self.groups, group_idx, scale)
    }

    fn state_dict(&self) -> Result<StateDict<B>> {
        let mut out = StateDict::new();
        if let Some(dev) = first_group_device(&self.groups) {
            let effective_step = if self.device_step_dirty
                && let Some(ref step_t) = self.device_step
            {
                let mut raw = [0u8; 4];
                step_t.device().backend().read_device_bytes_at(
                    step_t.storage().buffer(),
                    0,
                    &mut raw,
                )?;
                u64::from(u32::from_ne_bytes(raw))
            } else {
                self.step_count
            };
            out.insert("step".to_owned(), encode_step_tensor(&dev, effective_step)?);
        }
        for (gi, g_states) in self.states.iter().enumerate() {
            for (pi, st) in g_states.iter().enumerate() {
                if let Some(st) = st {
                    match &st.moment {
                        AdamMoment::Fp32(fp32) => {
                            out.insert(format!("g{gi}.p{pi}.m"), fp32.m.deep_copy()?);
                            out.insert(format!("g{gi}.p{pi}.v"), fp32.v.deep_copy()?);
                        }
                        AdamMoment::Q8(q8) => {
                            out.insert(format!("g{gi}.p{pi}.m_q"), q8.m_q.deep_copy()?);
                            out.insert(format!("g{gi}.p{pi}.m_scales"), q8.m_scales.deep_copy()?);
                            out.insert(format!("g{gi}.p{pi}.v_sqrt_q"), q8.v_sqrt_q.deep_copy()?);
                            out.insert(format!("g{gi}.p{pi}.v_scales"), q8.v_scales.deep_copy()?);
                        }
                    }
                    if let Some(master) = &st.master {
                        out.insert(format!("g{gi}.p{pi}.master"), master.deep_copy()?);
                    }
                }
            }
        }
        Ok(out)
    }

    fn load_state_dict(&mut self, state: &StateDict<B>) -> Result<()> {
        let new_step = match state.get("step") {
            Some(step_t) => decode_step_tensor(step_t)?,
            None => 0,
        };
        let mut new_states: Vec<Vec<Option<AdamParamState<B>>>> =
            Vec::with_capacity(self.groups.len());
        for (gi, group) in self.groups.iter().enumerate() {
            let mut g_states = Vec::with_capacity(group.params.len());
            for (pi, param) in group.params.iter().enumerate() {
                let p_shape = param.shape();
                let p_dims = p_shape.dims();
                let n = p_shape.numel();
                let n_blocks = n.div_ceil(OPTIM_Q8_BLOCK_SIZE).max(1);
                let km = format!("g{gi}.p{pi}.m");
                let kv = format!("g{gi}.p{pi}.v");
                let kmq = format!("g{gi}.p{pi}.m_q");
                let kms = format!("g{gi}.p{pi}.m_scales");
                let kvq = format!("g{gi}.p{pi}.v_sqrt_q");
                let kvs = format!("g{gi}.p{pi}.v_scales");
                let kmaster = format!("g{gi}.p{pi}.master");
                let has_fp32 = state.contains_key(&km) || state.contains_key(&kv);
                let has_q8 = state.contains_key(&kmq)
                    || state.contains_key(&kms)
                    || state.contains_key(&kvq)
                    || state.contains_key(&kvs);
                let master = if let Some(m_t) = state.get(&kmaster) {
                    validate_state_tensor(&kmaster, m_t, DType::F32, p_dims)?;
                    Some(m_t.deep_copy()?)
                } else {
                    None
                };
                if self.quantized_8bit {
                    if has_fp32 {
                        return Err(OptimError::InvalidConfig(format!(
                            "cannot load FP32 AdamW state for g{gi}.p{pi} into 8-bit AdamW"
                        )));
                    }
                    if has_q8 {
                        let mq = state.get(&kmq).ok_or_else(|| {
                            OptimError::InvalidConfig(format!("missing Q8 state key '{kmq}'"))
                        })?;
                        let ms = state.get(&kms).ok_or_else(|| {
                            OptimError::InvalidConfig(format!("missing Q8 state key '{kms}'"))
                        })?;
                        let vq = state.get(&kvq).ok_or_else(|| {
                            OptimError::InvalidConfig(format!("missing Q8 state key '{kvq}'"))
                        })?;
                        let vs = state.get(&kvs).ok_or_else(|| {
                            OptimError::InvalidConfig(format!("missing Q8 state key '{kvs}'"))
                        })?;
                        validate_state_tensor(&kmq, mq, DType::I8, &[n])?;
                        validate_state_tensor(&kms, ms, DType::F32, &[n_blocks])?;
                        validate_state_tensor(&kvq, vq, DType::U8, &[n])?;
                        validate_state_tensor(&kvs, vs, DType::F32, &[n_blocks])?;
                        g_states.push(Some(AdamParamState {
                            moment: AdamMoment::Q8(Box::new(AdamQ8Moment {
                                m_q: mq.deep_copy()?,
                                m_scales: ms.deep_copy()?,
                                v_sqrt_q: vq.deep_copy()?,
                                v_scales: vs.deep_copy()?,
                            })),
                            master,
                        }));
                    } else if master.is_some() {
                        return Err(OptimError::InvalidConfig(format!(
                            "found master weight '{kmaster}' without Q8 AdamW moments"
                        )));
                    } else {
                        g_states.push(None);
                    }
                } else {
                    if has_q8 {
                        return Err(OptimError::InvalidConfig(format!(
                            "cannot load 8-bit AdamW state for g{gi}.p{pi} into FP32 AdamW"
                        )));
                    }
                    if has_fp32 {
                        let m = state.get(&km).ok_or_else(|| {
                            OptimError::InvalidConfig(format!("missing FP32 state key '{km}'"))
                        })?;
                        let v = state.get(&kv).ok_or_else(|| {
                            OptimError::InvalidConfig(format!("missing FP32 state key '{kv}'"))
                        })?;
                        validate_state_tensor(&km, m, DType::F32, p_dims)?;
                        validate_state_tensor(&kv, v, DType::F32, p_dims)?;
                        g_states.push(Some(AdamParamState {
                            moment: AdamMoment::Fp32(Box::new(AdamFp32Moment {
                                m: m.deep_copy()?,
                                v: v.deep_copy()?,
                            })),
                            master,
                        }));
                    } else if master.is_some() {
                        return Err(OptimError::InvalidConfig(format!(
                            "found master weight '{kmaster}' without FP32 AdamW moments"
                        )));
                    } else {
                        g_states.push(None);
                    }
                }
            }
            new_states.push(g_states);
        }
        self.step_count = new_step;
        self.device_step = None;
        self.device_step_dirty = false;
        self.states = new_states;
        Ok(())
    }
}
