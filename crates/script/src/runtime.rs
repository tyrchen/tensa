//! Runtime types, deterministic scope tracker, filesystem sandbox, and conversion helpers
//! (`clade:DES-575`).
#![forbid(unsafe_code)]

use std::{
    cell::{Cell, RefCell},
    path::{Component, PathBuf},
    rc::Rc,
    time::Instant,
};

use serde_json::Value;
use tensa_autograd::Variable;
use tensa_graph::{GraphBuilder, JitBackend, JitCompiler};
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_pocketpy_sys::{PyArg, PyCallbackError, PyReturn, PyTypeHandle, PyVal};
use tensa_tensor::{Device, PrimBackend};

/// Maximum file size permitted by sandboxed script I/O (`64 MiB`).
pub(crate) const MAX_IO_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Shared handle to a live or scope-disposed [`Variable`].
pub(crate) type VarSlot<B> = Rc<RefCell<Option<Variable<B>>>>;

/// Entry tracked inside one `with tensa.scope():` frame.
type ScopeEntry<B> = (VarSlot<B>, Rc<Cell<bool>>);

/// Python `tensa.Parameter` userdata backed by a persistent [`Parameter`].
///
/// Parameters are never disposed by `with tensa.scope():`.
pub(crate) struct PyParam<B: PrimBackend> {
    pub(crate) param: Parameter<B>,
}

/// Deterministic tensor scope stack backing `with tensa.scope():`.
///
/// Any non-kept temporary `Tensor` created inside a scope has its underlying GPU/CPU buffer
/// released immediately when the scope exits, without waiting for PocketPy GC.
pub(crate) struct ScopeTracker<B: PrimBackend> {
    frames: RefCell<Vec<Vec<ScopeEntry<B>>>>,
}

impl<B: PrimBackend> ScopeTracker<B> {
    pub(crate) fn new() -> Self {
        Self {
            frames: RefCell::new(Vec::new()),
        }
    }

    pub(crate) fn push(&self) {
        self.frames.borrow_mut().push(Vec::new());
    }

    pub(crate) fn track_tensor(&self, slot: &VarSlot<B>, kept: &Rc<Cell<bool>>) {
        if let Some(frame) = self.frames.borrow_mut().last_mut() {
            frame.push((Rc::clone(slot), Rc::clone(kept)));
        }
    }

    pub(crate) fn pop_and_release(&self, device: &Device<B>) {
        if let Some(frame) = self.frames.borrow_mut().pop() {
            for (slot, kept) in frame {
                if !kept.get() {
                    let _ = slot.borrow_mut().take();
                }
            }
            let _ = device.reclaim_deferred();
        }
    }
}

/// Tracked `Tensor` userdata carrying a shared `kept` flag for [`ScopeTracker`].
pub(crate) struct TrackedTensor<B: PrimBackend> {
    slot: VarSlot<B>,
    kept: Rc<Cell<bool>>,
}

impl<B: PrimBackend> TrackedTensor<B> {
    pub(crate) fn new(var: Variable<B>, tracker: &ScopeTracker<B>) -> Self {
        let slot = Rc::new(RefCell::new(Some(var)));
        let kept = Rc::new(Cell::new(false));
        tracker.track_tensor(&slot, &kept);
        Self { slot, kept }
    }

    pub(crate) fn untracked(var: Variable<B>) -> Self {
        Self {
            slot: Rc::new(RefCell::new(Some(var))),
            kept: Rc::new(Cell::new(true)),
        }
    }

    pub(crate) fn var(&self) -> Result<Variable<B>, PyCallbackError> {
        self.slot.borrow().as_ref().cloned().ok_or_else(|| {
            PyCallbackError::runtime_error(
                "Tensor was released when its tensa.scope() exited; call .keep() to retain it",
            )
        })
    }

    pub(crate) fn keep(&self) {
        self.kept.set(true);
    }
}

/// Context manager object returned by `tensa.scope()`.
pub(crate) struct PyScopeCtx;

/// Context manager object returned by `tensa.no_grad()`.
pub(crate) struct PyNoGradCtx {
    pub(crate) prev_enabled: Cell<bool>,
}

/// Path-traversal-safe filesystem allowlist for `tensa.load_*` / `tensa.save_*` / `Session`.
#[derive(Debug, Clone)]
pub(crate) struct FsSandbox {
    allowed_roots: Vec<PathBuf>,
}

impl FsSandbox {
    #[allow(clippy::disallowed_methods)]
    pub(crate) fn new(roots: &[PathBuf]) -> Self {
        let mut canonical = Vec::new();
        for r in roots {
            if let Ok(c) = std::fs::canonicalize(r) {
                canonical.push(c);
            }
        }
        if canonical.is_empty()
            && let Ok(cwd) = std::env::current_dir()
            && let Ok(c) = std::fs::canonicalize(cwd)
        {
            canonical.push(c);
        }
        Self {
            allowed_roots: canonical,
        }
    }

    fn validate_raw_path(raw: &str) -> Result<PathBuf, PyCallbackError> {
        if raw.is_empty() || raw.len() > 4096 || raw.contains('\0') {
            return Err(PyCallbackError::value_error("invalid filesystem path"));
        }
        let p = PathBuf::from(raw);
        for comp in p.components() {
            if matches!(comp, Component::ParentDir) {
                return Err(PyCallbackError::value_error(format!(
                    "path traversal (`..`) is forbidden: `{raw}`"
                )));
            }
        }
        Ok(p)
    }

    /// Resolves an existing file or directory path for reading, enforcing allowlist containment.
    #[allow(clippy::disallowed_methods)]
    pub(crate) fn resolve_read(&self, raw: &str) -> Result<PathBuf, PyCallbackError> {
        let p = Self::validate_raw_path(raw)?;
        let candidate = if p.is_absolute() {
            p
        } else {
            self.allowed_roots
                .first()
                .cloned()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(p)
        };
        let canon = std::fs::canonicalize(&candidate).map_err(|e| {
            PyCallbackError::runtime_error(format!("cannot resolve path `{raw}`: {e}"))
        })?;
        if !self
            .allowed_roots
            .iter()
            .any(|root| canon.starts_with(root))
        {
            return Err(PyCallbackError::value_error(format!(
                "path `{raw}` is outside authorized directories (pass --allow-dir to grant access)"
            )));
        }
        Ok(canon)
    }

    /// Resolves a target path for writing (creating missing parent directories inside the
    /// authorized root if needed).
    #[allow(clippy::disallowed_methods)]
    pub(crate) fn resolve_write(&self, raw: &str) -> Result<PathBuf, PyCallbackError> {
        let p = Self::validate_raw_path(raw)?;
        let candidate = if p.is_absolute() {
            p
        } else {
            self.allowed_roots
                .first()
                .cloned()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(p)
        };
        let file_name = candidate
            .file_name()
            .ok_or_else(|| PyCallbackError::value_error("write path must include a file name"))?
            .to_owned();
        let parent = candidate
            .parent()
            .ok_or_else(|| PyCallbackError::value_error("write path must have a parent dir"))?;

        // Find the deepest existing ancestor and verify it stays inside an authorized root.
        let mut ancestor = parent.to_path_buf();
        while !ancestor.exists() {
            if !ancestor.pop() {
                return Err(PyCallbackError::value_error(format!(
                    "write path `{raw}` has no existing authorized ancestor"
                )));
            }
        }
        let canon_ancestor = std::fs::canonicalize(&ancestor).map_err(|e| {
            PyCallbackError::runtime_error(format!("cannot resolve parent `{raw}`: {e}"))
        })?;
        if !self
            .allowed_roots
            .iter()
            .any(|root| canon_ancestor.starts_with(root))
        {
            return Err(PyCallbackError::value_error(format!(
                "write path `{raw}` is outside authorized directories (pass --allow-dir to grant \
                 access)"
            )));
        }
        std::fs::create_dir_all(parent).map_err(|e| {
            PyCallbackError::runtime_error(format!("failed to create parent directory: {e}"))
        })?;
        let canon_parent = std::fs::canonicalize(parent).map_err(|e| {
            PyCallbackError::runtime_error(format!("cannot canonicalize parent dir: {e}"))
        })?;
        if !self
            .allowed_roots
            .iter()
            .any(|root| canon_parent.starts_with(root))
        {
            return Err(PyCallbackError::value_error(format!(
                "write path `{raw}` escaped authorized directory via symlink"
            )));
        }
        Ok(canon_parent.join(file_name))
    }
}

/// Registered Python custom type handles inside one `tensa-script` VM.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScriptTypes {
    pub(crate) tensor: PyTypeHandle,
    pub(crate) param: PyTypeHandle,
    pub(crate) optim: PyTypeHandle,
    pub(crate) lr_sched: PyTypeHandle,
    pub(crate) linear: PyTypeHandle,
    pub(crate) embedding: PyTypeHandle,
    pub(crate) rms_norm: PyTypeHandle,
    pub(crate) layer_norm: PyTypeHandle,
    pub(crate) scope: PyTypeHandle,
    pub(crate) no_grad: PyTypeHandle,
    pub(crate) trace_tensor: PyTypeHandle,
    pub(crate) compiled_graph: PyTypeHandle,
    pub(crate) session: PyTypeHandle,
}

/// Shared single-thread runtime state held by all Python closures in one VM.
pub(crate) struct ScriptRuntime<B: JitBackend + TrainBackend + 'static> {
    pub(crate) device: Device<B>,
    pub(crate) device_name: &'static str,
    pub(crate) scopes: ScopeTracker<B>,
    pub(crate) sandbox: FsSandbox,
    pub(crate) types: ScriptTypes,
    pub(crate) jit: JitCompiler<B>,
    pub(crate) active_trace: RefCell<Option<Rc<RefCell<GraphBuilder>>>>,
    pub(crate) started_at: Instant,
}

impl<B: JitBackend + TrainBackend + 'static> ScriptRuntime<B> {
    pub(crate) fn wrap_var(&self, var: Variable<B>) -> PyReturn {
        PyReturn::userdata(self.types.tensor, TrackedTensor::new(var, &self.scopes))
    }

    pub(crate) fn wrap_param(&self, param: Parameter<B>) -> PyReturn {
        PyReturn::userdata(self.types.param, PyParam { param })
    }

    pub(crate) fn extract_var(&self, arg: &PyArg<'_>) -> Result<Variable<B>, PyCallbackError> {
        if let Some(t) = arg.downcast_ref::<TrackedTensor<B>>(self.types.tensor) {
            return t.var();
        }
        if let Some(p) = arg.downcast_ref::<PyParam<B>>(self.types.param) {
            return Ok(p.param.var());
        }
        Err(PyCallbackError::type_error("expected Tensor or Parameter"))
    }
}

/// Converts any Display error into a Python `RuntimeError`.
pub(crate) fn map_err(e: impl std::fmt::Display) -> PyCallbackError {
    PyCallbackError::runtime_error(e.to_string())
}

/// Parses a Python `int`, `list`, or `tuple` of non-negative dimension sizes.
pub(crate) fn parse_shape(arg: &PyArg<'_>) -> Result<Vec<usize>, PyCallbackError> {
    if arg.is_int() {
        let d = arg.as_int()?;
        let u = usize::try_from(d)
            .map_err(|_| PyCallbackError::value_error(format!("negative dimension: {d}")))?;
        return Ok(vec![u]);
    }
    let items = arg.as_seq()?;
    let mut dims = Vec::with_capacity(items.len());
    for item in &items {
        let d = item.as_int()?;
        let u = usize::try_from(d)
            .map_err(|_| PyCallbackError::value_error(format!("negative dimension: {d}")))?;
        dims.push(u);
    }
    Ok(dims)
}

/// Parses a Python `list` or `tuple` of shape dims allowing one `-1` wildcard for `reshape`.
pub(crate) fn parse_reshape(arg: &PyArg<'_>, numel: usize) -> Result<Vec<usize>, PyCallbackError> {
    let items = arg.as_seq()?;
    let mut raw = Vec::with_capacity(items.len());
    let mut neg_idx: Option<usize> = None;
    let mut known_prod: usize = 1;
    for (i, item) in items.iter().enumerate() {
        let d = item.as_int()?;
        if d == -1 {
            if neg_idx.is_some() {
                return Err(PyCallbackError::value_error(
                    "reshape allows at most one -1 dimension",
                ));
            }
            neg_idx = Some(i);
            raw.push(0);
        } else if d < 0 {
            return Err(PyCallbackError::value_error(format!(
                "invalid reshape dimension: {d}"
            )));
        } else {
            let u = d as usize;
            known_prod = known_prod
                .checked_mul(u)
                .ok_or_else(|| PyCallbackError::value_error("reshape product overflow"))?;
            raw.push(u);
        }
    }
    if let Some(idx) = neg_idx {
        if known_prod == 0 || !numel.is_multiple_of(known_prod) {
            return Err(PyCallbackError::value_error(format!(
                "cannot infer -1 dimension for numel={numel} with known product={known_prod}"
            )));
        }
        raw[idx] = numel / known_prod;
    }
    Ok(raw)
}

/// Recursively parses a Python scalar or nested `list`/`tuple` of floats into `(flat_f32, shape)`.
pub(crate) fn parse_nested_f32(arg: &PyArg<'_>) -> Result<(Vec<f32>, Vec<usize>), PyCallbackError> {
    if arg.is_float() || arg.is_int() {
        return Ok((vec![arg.as_float()? as f32], vec![1]));
    }
    let mut flat = Vec::new();
    let shape = parse_nested_rec(arg, &mut flat)?;
    Ok((flat, shape))
}

fn parse_nested_rec(arg: &PyArg<'_>, out: &mut Vec<f32>) -> Result<Vec<usize>, PyCallbackError> {
    let items = arg.as_seq()?;
    if items.is_empty() {
        return Err(PyCallbackError::value_error(
            "empty sequences are not supported in tensor()",
        ));
    }
    let first = &items[0];
    if first.is_float() || first.is_int() {
        for item in &items {
            out.push(item.as_float()? as f32);
        }
        Ok(vec![items.len()])
    } else {
        let mut expected_sub: Option<Vec<usize>> = None;
        for item in &items {
            let sub = parse_nested_rec(item, out)?;
            if let Some(ref prev) = expected_sub {
                if *prev != sub {
                    return Err(PyCallbackError::value_error(
                        "ragged nested sequences are not supported in tensor()",
                    ));
                }
            } else {
                expected_sub = Some(sub);
            }
        }
        let mut shape = vec![items.len()];
        if let Some(sub) = expected_sub {
            shape.extend(sub);
        }
        Ok(shape)
    }
}

/// Recursively parses a Python nested `list`/`tuple` of integers into `(flat_i32, shape)`.
pub(crate) fn parse_nested_i32(arg: &PyArg<'_>) -> Result<(Vec<i32>, Vec<usize>), PyCallbackError> {
    if arg.is_int() {
        let v = i32::try_from(arg.as_int()?)
            .map_err(|_| PyCallbackError::value_error("integer out of i32 range"))?;
        return Ok((vec![v], vec![1]));
    }
    let mut flat = Vec::new();
    let shape = parse_nested_i32_rec(arg, &mut flat)?;
    Ok((flat, shape))
}

fn parse_nested_i32_rec(
    arg: &PyArg<'_>,
    out: &mut Vec<i32>,
) -> Result<Vec<usize>, PyCallbackError> {
    let items = arg.as_seq()?;
    if items.is_empty() {
        return Err(PyCallbackError::value_error("empty index sequence"));
    }
    if items[0].is_int() {
        for item in &items {
            let v = i32::try_from(item.as_int()?)
                .map_err(|_| PyCallbackError::value_error("integer out of i32 range"))?;
            out.push(v);
        }
        Ok(vec![items.len()])
    } else {
        let mut expected_sub: Option<Vec<usize>> = None;
        for item in &items {
            let sub = parse_nested_i32_rec(item, out)?;
            if let Some(ref prev) = expected_sub {
                if *prev != sub {
                    return Err(PyCallbackError::value_error("ragged index sequence"));
                }
            } else {
                expected_sub = Some(sub);
            }
        }
        let mut shape = vec![items.len()];
        if let Some(sub) = expected_sub {
            shape.extend(sub);
        }
        Ok(shape)
    }
}

/// Converts a flat `f32` buffer and `dims` into nested Python `list`s.
pub(crate) fn flat_to_py_list(data: &[f32], dims: &[usize]) -> PyReturn {
    if dims.is_empty() {
        return data.first().map_or(PyReturn::List(Vec::new()), |&v| {
            PyReturn::Float(f64::from(v))
        });
    }
    if dims.len() == 1 {
        return PyReturn::List(
            data.iter()
                .map(|&v| PyReturn::Float(f64::from(v)))
                .collect(),
        );
    }
    let stride: usize = dims[1..].iter().product();
    let mut rows = Vec::with_capacity(dims[0]);
    for chunk in data.chunks(stride) {
        rows.push(flat_to_py_list(chunk, &dims[1..]));
    }
    PyReturn::List(rows)
}

/// Applies Python `__getitem__` indexing (`x[i]`, `x[a:b]`, `x[:, 1:4]`, `x[0, :]`) via
/// differentiable `Variable::narrow` and `Variable::squeeze`.
pub(crate) fn apply_getitem<B: PrimBackend>(
    var: &Variable<B>,
    key: &PyArg<'_>,
) -> Result<Variable<B>, PyCallbackError> {
    let indices = if key.is_tuple() {
        key.as_seq()?
    } else {
        vec![*key]
    };
    if indices.len() > var.rank() {
        return Err(PyCallbackError::index_error(format!(
            "too many indices ({}) for tensor of rank {}",
            indices.len(),
            var.rank()
        )));
    }

    let mut cur = var.clone();
    let mut squeeze_dims: Vec<i32> = Vec::new();
    for (axis, idx) in indices.iter().enumerate() {
        let dim_len = cur.dims()[axis] as i64;
        if idx.is_int() {
            let mut pos = idx.as_int()?;
            if pos < 0 {
                pos += dim_len;
            }
            if pos < 0 || pos >= dim_len {
                return Err(PyCallbackError::index_error(format!(
                    "index {pos} out of bounds for axis {axis} with size {dim_len}"
                )));
            }
            cur = cur.narrow(axis as i32, pos as usize, 1).map_err(map_err)?;
            squeeze_dims.push(axis as i32);
        } else if idx.is_slice() {
            let sl = idx.as_slice()?;
            if let Some(step) = sl.step
                && step != 1
            {
                return Err(PyCallbackError::value_error(
                    "slice step != 1 is not supported",
                ));
            }
            let norm = |v: i64| -> usize {
                let shifted = if v < 0 { v + dim_len } else { v };
                shifted.clamp(0, dim_len) as usize
            };
            let start = sl.start.map_or(0, norm);
            let stop = sl.stop.map_or(dim_len as usize, norm);
            if stop <= start {
                return Err(PyCallbackError::index_error(format!(
                    "empty slice {start}:{stop} on axis {axis}"
                )));
            }
            cur = cur
                .narrow(axis as i32, start, stop - start)
                .map_err(map_err)?;
        } else {
            return Err(PyCallbackError::type_error(
                "tensor indices must be integers, slices, or a tuple thereof",
            ));
        }
    }

    for axis in squeeze_dims.into_iter().rev() {
        if cur.rank() > 1 {
            cur = cur.squeeze(Some(axis)).map_err(map_err)?;
        }
    }
    Ok(cur)
}

/// Converts a `serde_json::Value` into a [`PyReturn`].
pub(crate) fn json_to_py_return(v: Value) -> PyReturn {
    match v {
        Value::Null => PyReturn::None,
        Value::Bool(b) => PyReturn::Bool(b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                PyReturn::Int(i)
            } else {
                PyReturn::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(s) => PyReturn::Str(s),
        Value::Array(arr) => PyReturn::List(arr.into_iter().map(json_to_py_return).collect()),
        Value::Object(map) => PyReturn::Dict(
            map.into_iter()
                .map(|(k, v)| (k, json_to_py_return(v)))
                .collect(),
        ),
    }
}

/// Converts a [`PyVal`] into a `serde_json::Value`.
pub(crate) fn py_val_to_json(val: PyVal) -> Result<Value, PyCallbackError> {
    match val {
        PyVal::None => Ok(Value::Null),
        PyVal::Bool(b) => Ok(Value::Bool(b)),
        PyVal::Int(i) => Ok(Value::Number(i.into())),
        PyVal::Float(f) => serde_json::Number::from_f64(f)
            .map(Value::Number)
            .ok_or_else(|| {
                PyCallbackError::value_error("cannot serialize non-finite float to JSON")
            }),
        PyVal::Str(s) => Ok(Value::String(s)),
        PyVal::List(items) => Ok(Value::Array(
            items
                .into_iter()
                .map(py_val_to_json)
                .collect::<Result<_, _>>()?,
        )),
        PyVal::Dict(entries) => {
            let mut map = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                map.insert(k, py_val_to_json(v)?);
            }
            Ok(Value::Object(map))
        }
    }
}
