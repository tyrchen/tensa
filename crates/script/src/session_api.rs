//! In-process zero-copy 7-primitive LLM Training Session (`tensa.Session`, `clade:DES-575`).
//!
//! Mirrors the HTTP Trainer API (`sdk/python/tensa_sdk/client.py`, `clade:DES-553`) directly
//! inside the same process over `CausalLmModel`, `CausalLoraTrainer`, and `CausalSampler` with
//! zero HTTP/JSON overhead and full CUDA Graph / Metal acceleration.
#![forbid(unsafe_code)]

use std::{cell::RefCell, rc::Rc, sync::Arc};

use sha2::{Digest, Sha256};
use tensa_graph::JitBackend;
use tensa_lm_train::{
    BaseQuantMode, CausalExample, CausalLmModel, CausalLoraConfig, CausalLoraTrainer,
    CausalSampler, ChatMessage, LoraTarget, SamplingParams, SplitMix64,
};
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};
use tensa_pocketpy_sys::{PyArg, PyCallbackError, PyModuleHandle, PyReturn, PyVm};

use crate::runtime::{ScriptRuntime, map_err};

struct SessionInner<B: TrainBackend> {
    trainer: CausalLoraTrainer<B>,
    sampler: Option<CausalSampler<B>>,
    sampler_cap: usize,
    default_lr: f32,
    rng: SplitMix64,
}

/// Reference-counted Python handle to a live or closed LLM training session.
struct PySession<B: TrainBackend>(Rc<RefCell<Option<SessionInner<B>>>>);

impl<B: TrainBackend> PySession<B> {
    fn with_mut<R>(
        &self,
        f: impl FnOnce(&mut SessionInner<B>) -> Result<R, PyCallbackError>,
    ) -> Result<R, PyCallbackError> {
        let mut guard = self
            .0
            .try_borrow_mut()
            .map_err(|_| PyCallbackError::runtime_error("Session is already borrowed"))?;
        let inner = guard
            .as_mut()
            .ok_or_else(|| PyCallbackError::runtime_error("Session has already been closed"))?;
        f(inner)
    }

    fn close(&self) {
        if let Ok(mut guard) = self.0.try_borrow_mut() {
            let _ = guard.take();
        }
    }
}

fn parse_quant_mode(spec: &str, group_size: u32) -> Result<BaseQuantMode, PyCallbackError> {
    if !matches!(group_size, 32 | 64 | 128) {
        return Err(PyCallbackError::value_error(format!(
            "group_size must be 32, 64, or 128; got {group_size}"
        )));
    }
    match spec.trim().to_ascii_lowercase().as_str() {
        "bf16" | "native" => Ok(BaseQuantMode::Bf16),
        "q8" => Ok(BaseQuantMode::Q8 { group_size }),
        "q4" => Ok(BaseQuantMode::Q4 { group_size }),
        "dynamic_q4" | "dq4" => Ok(BaseQuantMode::DynamicQ4 { group_size }),
        other => Err(PyCallbackError::value_error(format!(
            "unknown quant mode `{other}` (expected bf16, q8, q4, or dynamic_q4)"
        ))),
    }
}

fn parse_examples(arg: &PyArg<'_>) -> Result<Vec<CausalExample>, PyCallbackError> {
    let seq = arg.as_seq()?;
    let mut out = Vec::with_capacity(seq.len());
    for item in seq {
        let entries = item.as_dict_entries()?;
        let mut input_ids: Option<Vec<u32>> = None;
        let mut targets: Option<Vec<u32>> = None;
        for (k, v) in entries {
            match k.as_str() {
                "inputIds" | "input_ids" => {
                    let ids = v.as_seq()?;
                    let mut parsed = Vec::with_capacity(ids.len());
                    for tok in ids {
                        let id = u32::try_from(tok.as_int()?).map_err(|_| {
                            PyCallbackError::value_error("token id must be non-negative u32")
                        })?;
                        parsed.push(id);
                    }
                    input_ids = Some(parsed);
                }
                "targets" => {
                    let ids = v.as_seq()?;
                    let mut parsed = Vec::with_capacity(ids.len());
                    for tok in ids {
                        let raw = tok.as_int()?;
                        if raw < 0 {
                            parsed.push(CCE_IGNORE_INDEX);
                        } else {
                            let id = u32::try_from(raw).map_err(|_| {
                                PyCallbackError::value_error("target id out of u32 range")
                            })?;
                            parsed.push(id);
                        }
                    }
                    targets = Some(parsed);
                }
                _ => {}
            }
        }
        let input_ids =
            input_ids.ok_or_else(|| PyCallbackError::value_error("example missing `inputIds`"))?;
        let targets =
            targets.ok_or_else(|| PyCallbackError::value_error("example missing `targets`"))?;
        if input_ids.len() != targets.len() || input_ids.len() < 2 {
            return Err(PyCallbackError::value_error(format!(
                "example inputIds ({}) and targets ({}) must have equal length >= 2",
                input_ids.len(),
                targets.len()
            )));
        }
        out.push(CausalExample { input_ids, targets });
    }
    Ok(out)
}

fn parse_weights_flag(spec: &str) -> Result<bool, PyCallbackError> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "adapter" | "lora" => Ok(true),
        "base" | "ref" | "reference" => Ok(false),
        other => Err(PyCallbackError::value_error(format!(
            "weights must be 'adapter' or 'base', got `{other}`"
        ))),
    }
}

/// Registers `tensa.Session` and all 7-primitive Trainer methods onto `module`.
pub(crate) fn bind_session_api<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    let ty = rt.types.session;

    // --- Constructor ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(
            m,
            "Session(model, quant='q4', group_size=64, rank=16, alpha=0.0, targets='all', \
             lr=0.0001, weight_decay=0.01, grad_clip=1.0, optimizer_8bit=False, seed=42)",
            move |args| {
                let model_path = rt.sandbox.resolve_read(args[0].as_str()?)?;
                let quant_str = args[1].as_str()?;
                let group_size = u32::try_from(args[2].as_int()?)
                    .map_err(|_| PyCallbackError::value_error("invalid group_size"))?;
                let quant = parse_quant_mode(quant_str, group_size)?;
                let rank = usize::try_from(args[3].as_int()?)
                    .map_err(|_| PyCallbackError::value_error("rank must be >= 1"))?;
                let alpha_raw = args[4].as_float()? as f32;
                let alpha = if alpha_raw > 0.0 {
                    alpha_raw
                } else {
                    (rank as f32) * 2.0
                };
                let targets = LoraTarget::parse_spec(args[5].as_str()?).map_err(map_err)?;
                let default_lr = args[6].as_float()? as f32;
                let weight_decay = args[7].as_float()? as f32;
                let grad_clip = args[8].as_float()? as f32;
                let optimizer_8bit = args[9].as_bool()?;
                let seed = args[10].as_int()? as u64;

                let model = Arc::new(
                    CausalLmModel::load_with_quant(
                        Arc::clone(rt.device.backend()),
                        &model_path,
                        quant,
                    )
                    .map_err(map_err)?,
                );
                let lora_cfg = CausalLoraConfig {
                    rank,
                    alpha,
                    targets,
                    weight_decay,
                    grad_clip_norm: grad_clip,
                    optimizer_8bit,
                    seed,
                    ..CausalLoraConfig::default()
                };
                let trainer = CausalLoraTrainer::new(model, lora_cfg).map_err(map_err)?;
                Ok(PyReturn::userdata(
                    ty,
                    PySession(Rc::new(RefCell::new(Some(SessionInner {
                        trainer,
                        sampler: None,
                        sampler_cap: 0,
                        default_lr,
                        rng: SplitMix64::new(seed),
                    })))),
                ))
            },
        )?;
    }

    // --- Context manager & lifecycle ---
    vm.bind_method(ty, "__enter__(self)", move |args| {
        let sess = args[0]
            .downcast_ref::<PySession<B>>(ty)
            .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
        Ok(PyReturn::userdata(ty, PySession(Rc::clone(&sess.0))))
    })?;
    vm.bind_method(
        ty,
        "__exit__(self, exc_type=None, exc_val=None, exc_tb=None)",
        move |args| {
            let sess = args[0]
                .downcast_ref::<PySession<B>>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
            sess.close();
            Ok(PyReturn::Bool(false))
        },
    )?;
    vm.bind_method(ty, "close(self)", move |args| {
        let sess = args[0]
            .downcast_ref::<PySession<B>>(ty)
            .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
        sess.close();
        Ok(PyReturn::None)
    })?;

    // --- 1. render(messages, add_generation_prompt=True) ---
    vm.bind_method(
        ty,
        "render(self, messages, add_generation_prompt=True)",
        move |args| {
            let sess = args[0]
                .downcast_ref::<PySession<B>>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
            let seq = args[1].as_seq()?;
            let add_gen = args[2].as_bool()?;
            let mut msgs = Vec::with_capacity(seq.len());
            for item in seq {
                let entries = item.as_dict_entries()?;
                let mut role = String::new();
                let mut content = String::new();
                for (k, v) in entries {
                    if k == "role" {
                        role = v.as_str()?.to_owned();
                    } else if k == "content" {
                        content = v.as_str()?.to_owned();
                    }
                }
                if role.is_empty() {
                    return Err(PyCallbackError::value_error("message missing `role`"));
                }
                msgs.push(ChatMessage { role, content });
            }

            sess.with_mut(|inner| {
                let text = inner
                    .trainer
                    .model()
                    .chat_template
                    .render(&msgs, add_gen)
                    .map_err(map_err)?;
                let enc = inner
                    .trainer
                    .model()
                    .tokenizer
                    .encode(text.as_str(), false)
                    .map_err(map_err)?;
                let ids: Vec<PyReturn> = enc
                    .get_ids()
                    .iter()
                    .map(|&id| PyReturn::Int(i64::from(id)))
                    .collect();
                let mut hasher = Sha256::new();
                hasher.update(text.as_bytes());
                let raw_digest = hasher.finalize();
                let mut digest = String::with_capacity(64);
                for b in raw_digest {
                    use std::fmt::Write as _;
                    let _ = write!(&mut digest, "{b:02x}");
                }
                Ok(PyReturn::Dict(vec![
                    ("text".to_owned(), PyReturn::Str(text)),
                    ("tokenIds".to_owned(), PyReturn::List(ids)),
                    ("promptSha256".to_owned(), PyReturn::Str(digest)),
                ]))
            })
        },
    )?;

    // --- 2. sample(prompts, n=1, max_new_tokens=64, temperature=0.8, top_k=0, top_p=1.0,
    // weights='adapter') ---
    vm.bind_method(
        ty,
        "sample(self, prompts, n=1, max_new_tokens=64, temperature=0.8, top_k=0, top_p=1.0, \
         weights='adapter')",
        move |args| {
            let sess = args[0]
                .downcast_ref::<PySession<B>>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
            let prompt_items = args[1].as_seq()?;
            let n = usize::try_from(args[2].as_int()?)
                .map_err(|_| PyCallbackError::value_error("n must be >= 1"))?;
            let max_new_tokens = usize::try_from(args[3].as_int()?)
                .map_err(|_| PyCallbackError::value_error("max_new_tokens must be >= 1"))?;
            let temperature = args[4].as_float()? as f32;
            let top_k = usize::try_from(args[5].as_int()?)
                .map_err(|_| PyCallbackError::value_error("top_k must be >= 0"))?;
            let top_p = args[6].as_float()? as f32;
            let apply_lora = parse_weights_flag(args[7].as_str()?)?;

            let mut parsed_prompts: Vec<Vec<u32>> = Vec::with_capacity(prompt_items.len());
            for p in prompt_items {
                if p.is_dict() {
                    let entries = p.as_dict_entries()?;
                    let mut ids_opt = None;
                    for (k, v) in entries {
                        if k == "promptIds" || k == "prompt_ids" {
                            let seq = v.as_seq()?;
                            let mut ids = Vec::with_capacity(seq.len());
                            for tok in seq {
                                ids.push(u32::try_from(tok.as_int()?).map_err(|_| {
                                    PyCallbackError::value_error("token id out of u32 range")
                                })?);
                            }
                            ids_opt = Some(ids);
                        }
                    }
                    parsed_prompts.push(ids_opt.ok_or_else(|| {
                        PyCallbackError::value_error("prompt dict missing `promptIds`")
                    })?);
                } else {
                    let seq = p.as_seq()?;
                    let mut ids = Vec::with_capacity(seq.len());
                    for tok in seq {
                        ids.push(u32::try_from(tok.as_int()?).map_err(|_| {
                            PyCallbackError::value_error("token id out of u32 range")
                        })?);
                    }
                    parsed_prompts.push(ids);
                }
            }

            let params = SamplingParams {
                max_new_tokens,
                temperature,
                top_k,
                top_p,
                stop_token_ids: Vec::new(),
            };

            sess.with_mut(|inner| {
                let max_prompt = parsed_prompts.iter().map(Vec::len).max().unwrap_or(1);
                let cap = max_prompt.saturating_add(max_new_tokens).max(64);
                if inner.sampler.is_none() || cap > inner.sampler_cap {
                    let s = CausalSampler::allocate(
                        inner.trainer.model().dev.as_ref(),
                        &inner.trainer.model().config,
                        cap,
                    )
                    .map_err(map_err)?;
                    inner.sampler = Some(s);
                    inner.sampler_cap = cap;
                }
                let Some(ref mut sampler) = inner.sampler else {
                    return Err(PyCallbackError::runtime_error("sampler unavailable"));
                };

                let mut completions = Vec::new();
                for (prompt_index, p_ids) in parsed_prompts.iter().enumerate() {
                    let group = sampler
                        .generate_rollout_group(
                            &mut inner.trainer,
                            p_ids,
                            n,
                            &params,
                            apply_lora,
                            &mut inner.rng,
                        )
                        .map_err(map_err)?;
                    for r in group {
                        let text = inner
                            .trainer
                            .model()
                            .tokenizer
                            .decode(&r.completion_ids, true)
                            .unwrap_or_default();
                        completions.push(PyReturn::Dict(vec![
                            ("promptIndex".to_owned(), PyReturn::Int(prompt_index as i64)),
                            ("text".to_owned(), PyReturn::Str(text)),
                            (
                                "completionIds".to_owned(),
                                PyReturn::List(
                                    r.completion_ids
                                        .iter()
                                        .map(|&id| PyReturn::Int(i64::from(id)))
                                        .collect(),
                                ),
                            ),
                            (
                                "logprobs".to_owned(),
                                PyReturn::List(
                                    r.sampling_logprobs
                                        .iter()
                                        .map(|&lp| PyReturn::Float(f64::from(lp)))
                                        .collect(),
                                ),
                            ),
                            ("meanEntropy".to_owned(), PyReturn::Float(r.mean_entropy())),
                            ("finishedEos".to_owned(), PyReturn::Bool(r.finished_eos)),
                        ]));
                    }
                }
                Ok(PyReturn::Dict(vec![(
                    "completions".to_owned(),
                    PyReturn::List(completions),
                )]))
            })
        },
    )?;

    // --- 3. forward(examples, weights='adapter') ---
    vm.bind_method(
        ty,
        "forward(self, examples, weights='adapter')",
        move |args| {
            let sess = args[0]
                .downcast_ref::<PySession<B>>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
            let examples = parse_examples(&args[1])?;
            let apply_lora = parse_weights_flag(args[2].as_str()?)?;
            let refs: Vec<&CausalExample> = examples.iter().collect();

            sess.with_mut(|inner| {
                let outs = inner
                    .trainer
                    .forward_logprobs_batch(&refs, apply_lora)
                    .map_err(map_err)?;
                let py_outs = outs
                    .into_iter()
                    .map(|o| {
                        PyReturn::Dict(vec![
                            ("meanNll".to_owned(), PyReturn::Float(o.mean_nll)),
                            (
                                "supervisedTokens".to_owned(),
                                PyReturn::Int(o.supervised_tokens as i64),
                            ),
                            (
                                "logprobs".to_owned(),
                                PyReturn::List(
                                    o.logprobs
                                        .into_iter()
                                        .map(|v| PyReturn::Float(f64::from(v)))
                                        .collect(),
                                ),
                            ),
                        ])
                    })
                    .collect();
                Ok(PyReturn::Dict(vec![(
                    "outputs".to_owned(),
                    PyReturn::List(py_outs),
                )]))
            })
        },
    )?;

    // --- 4. forward_backward(examples, loss=None, zero_grad=True) ---
    vm.bind_method(
        ty,
        "forward_backward(self, examples, loss=None, zero_grad=True)",
        move |args| {
            let sess = args[0]
                .downcast_ref::<PySession<B>>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
            let examples = parse_examples(&args[1])?;
            let zero_grad = args[3].as_bool()?;

            // Parse optional loss dict: None / {"type": "sft", "weight": 1.0} / {"type": "linear",
            // "coeffs": [[...]]}
            let mut mode_linear_coeffs: Option<Vec<Vec<f32>>> = None;
            let mut sft_weight: f32 = 1.0;
            if !args[2].is_none() {
                let entries = args[2].as_dict_entries()?;
                let mut kind = String::from("sft");
                let mut coeffs_opt: Option<Vec<Vec<f32>>> = None;
                for (k, v) in entries {
                    match k.as_str() {
                        "type" => kind = v.as_str()?.to_owned(),
                        "weight" => sft_weight = v.as_float()? as f32,
                        "coeffs" => {
                            let outer = v.as_seq()?;
                            let mut rows = Vec::with_capacity(outer.len());
                            for row in outer {
                                let vals = row.as_seq()?;
                                let mut parsed = Vec::with_capacity(vals.len());
                                for c in vals {
                                    parsed.push(c.as_float()? as f32);
                                }
                                rows.push(parsed);
                            }
                            coeffs_opt = Some(rows);
                        }
                        _ => {}
                    }
                }
                match kind.as_str() {
                    "sft" => {}
                    "linear" => {
                        mode_linear_coeffs = Some(coeffs_opt.ok_or_else(|| {
                            PyCallbackError::value_error("linear loss requires `coeffs`")
                        })?);
                    }
                    other => {
                        return Err(PyCallbackError::value_error(format!(
                            "unknown loss type `{other}` (expected 'sft' or 'linear')"
                        )));
                    }
                }
            }

            let refs: Vec<&CausalExample> = examples.iter().collect();
            sess.with_mut(|inner| {
                if zero_grad {
                    inner.trainer.zero_grad().map_err(map_err)?;
                }
                let stats = if let Some(ref coeffs) = mode_linear_coeffs {
                    let c_refs: Vec<&[f32]> = coeffs.iter().map(Vec::as_slice).collect();
                    inner
                        .trainer
                        .forward_backward_linear_batch(&refs, &c_refs)
                        .map_err(map_err)?
                } else {
                    inner
                        .trainer
                        .forward_backward_sft_batch(&refs, sft_weight)
                        .map_err(map_err)?
                };
                let total_tok: usize = stats.iter().map(|s| s.supervised_tokens).sum();
                let weighted_nll: f64 = stats
                    .iter()
                    .map(|s| s.mean_nll * (s.supervised_tokens as f64))
                    .sum();
                let mean_nll = if total_tok > 0 {
                    weighted_nll / (total_tok as f64)
                } else {
                    0.0
                };
                let py_stats = stats
                    .into_iter()
                    .map(|s| {
                        PyReturn::Dict(vec![
                            ("totalLoss".to_owned(), PyReturn::Float(s.total_loss)),
                            ("meanNll".to_owned(), PyReturn::Float(s.mean_nll)),
                            (
                                "supervisedTokens".to_owned(),
                                PyReturn::Int(s.supervised_tokens as i64),
                            ),
                        ])
                    })
                    .collect();
                Ok(PyReturn::Dict(vec![
                    ("meanNll".to_owned(), PyReturn::Float(mean_nll)),
                    (
                        "supervisedTokens".to_owned(),
                        PyReturn::Int(total_tok as i64),
                    ),
                    ("stats".to_owned(), PyReturn::List(py_stats)),
                ]))
            })
        },
    )?;

    // --- 5. optim_step(lr=0.0) & zero_grad() ---
    vm.bind_method(ty, "optim_step(self, lr=None)", move |args| {
        let sess = args[0]
            .downcast_ref::<PySession<B>>(ty)
            .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
        let lr_override = if args[1].is_none() {
            None
        } else {
            let v = args[1].as_float()? as f32;
            if !(v.is_finite() && v >= 0.0) {
                return Err(PyCallbackError::value_error(format!(
                    "optim_step lr must be finite and >= 0, got {v}"
                )));
            }
            Some(v)
        };
        sess.with_mut(|inner| {
            let lr = lr_override.unwrap_or(inner.default_lr);
            let s = inner.trainer.optim_step(lr).map_err(map_err)?;
            Ok(PyReturn::Dict(vec![
                ("step".to_owned(), PyReturn::Int(s.step as i64)),
                ("lr".to_owned(), PyReturn::Float(f64::from(s.lr))),
                (
                    "gradNorm".to_owned(),
                    PyReturn::Float(f64::from(s.grad_norm)),
                ),
                (
                    "gradScale".to_owned(),
                    PyReturn::Float(f64::from(s.grad_scale)),
                ),
            ]))
        })
    })?;
    vm.bind_method(ty, "zero_grad(self)", move |args| {
        let sess = args[0]
            .downcast_ref::<PySession<B>>(ty)
            .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
        sess.with_mut(|inner| {
            inner.trainer.zero_grad().map_err(map_err)?;
            Ok(PyReturn::None)
        })
    })?;

    // --- 6. save_state / load_state / export ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(
            ty,
            "save_state(self, out_dir, epoch=0, cursor=0)",
            move |args| {
                let sess = args[0]
                    .downcast_ref::<PySession<B>>(ty)
                    .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
                let out_dir = rt.sandbox.resolve_write_dir(args[1].as_str()?)?;
                let epoch = usize::try_from(args[2].as_int()?)
                    .map_err(|_| PyCallbackError::value_error("epoch must be >= 0"))?;
                let cursor = usize::try_from(args[3].as_int()?)
                    .map_err(|_| PyCallbackError::value_error("cursor must be >= 0"))?;
                sess.with_mut(|inner| {
                    let rng_state = inner.rng.state();
                    inner
                        .trainer
                        .save_state(&out_dir, epoch, cursor, rng_state)
                        .map_err(map_err)?;
                    Ok(PyReturn::None)
                })
            },
        )?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "load_state(self, ckpt_dir)", move |args| {
            let sess = args[0]
                .downcast_ref::<PySession<B>>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
            let ckpt_dir = rt.sandbox.resolve_read(args[1].as_str()?)?;
            sess.with_mut(|inner| {
                let meta = inner.trainer.load_state(&ckpt_dir).map_err(map_err)?;
                inner.rng = SplitMix64::from_state(meta.rng_state);
                Ok(PyReturn::Dict(vec![
                    ("step".to_owned(), PyReturn::Int(meta.step as i64)),
                    ("epoch".to_owned(), PyReturn::Int(meta.epoch as i64)),
                    ("cursor".to_owned(), PyReturn::Int(meta.data_cursor as i64)),
                ]))
            })
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "export(self, out_dir, prompt_digest='')", move |args| {
            let sess = args[0]
                .downcast_ref::<PySession<B>>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
            let out_dir = rt.sandbox.resolve_write_dir(args[1].as_str()?)?;
            let digest = args[2].as_str()?.to_owned();
            sess.with_mut(|inner| {
                inner
                    .trainer
                    .export_peft(&out_dir, &digest)
                    .map_err(map_err)?;
                Ok(PyReturn::None)
            })
        })?;
    }

    // --- 7. stats() ---
    vm.bind_method(ty, "stats(self)", move |args| {
        let sess = args[0]
            .downcast_ref::<PySession<B>>(ty)
            .ok_or_else(|| PyCallbackError::type_error("expected Session"))?;
        sess.with_mut(|inner| {
            let gs = inner.trainer.step_graph_stats();
            Ok(PyReturn::Dict(vec![
                (
                    "trainableParams".to_owned(),
                    PyReturn::Int(inner.trainer.trainable_param_count() as i64),
                ),
                (
                    "trainerMemoryBytes".to_owned(),
                    PyReturn::Int(inner.trainer.trainer_memory_bytes() as i64),
                ),
                (
                    "modelMemoryBytes".to_owned(),
                    PyReturn::Int(inner.trainer.model().memory_bytes() as i64),
                ),
                ("cudaGraphEnabled".to_owned(), PyReturn::Bool(gs.enabled)),
                (
                    "cudaGraphCaptures".to_owned(),
                    PyReturn::Int(gs.captures as i64),
                ),
                ("cudaGraphHits".to_owned(), PyReturn::Int(gs.hits as i64)),
            ]))
        })
    })?;

    Ok(())
}
