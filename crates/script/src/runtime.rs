//! Runtime types, deterministic scope tracker, filesystem sandbox, and conversion helpers
//! (`clade:DES-575`).
#![forbid(unsafe_code)]

use std::{
    cell::{Cell, RefCell},
    path::{Component, Path, PathBuf},
    rc::Rc,
    time::Instant,
};

use serde_json::Value;
use tensa_autograd::{Variable, set_grad_enabled};
use tensa_core::DType;
use tensa_graph::{GraphBuilder, JitBackend, JitCompiler};
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_pocketpy_sys::{PyArg, PyCallbackError, PyReturn, PyTypeHandle, PyVal};
use tensa_tensor::{Device, PrimBackend};

/// Maximum file size permitted by sandboxed script I/O (`64 MiB`).
pub(crate) const MAX_IO_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum recursion depth for nested Python sequences in `tensor()` / `Embedding`.
const MAX_NESTED_DEPTH: usize = 16;

/// Maximum total elements accepted in a single Python list -> `Tensor` conversion (`16M`).
const MAX_TENSOR_INIT_ELEMS: usize = 16 * 1024 * 1024;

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
/// Each pushed frame gets a unique `u64` ID so even abnormal exit paths (`break`, `continue`,
/// `return`, or exception skipping PocketPy's `__exit__`) release their exact frame on [`Drop`].
pub(crate) struct ScopeTracker<B: PrimBackend> {
    next_id: Cell<u64>,
    frames: RefCell<Vec<(u64, Vec<ScopeEntry<B>>)>>,
}

impl<B: PrimBackend> ScopeTracker<B> {
    pub(crate) fn new() -> Self {
        Self {
            next_id: Cell::new(1),
            frames: RefCell::new(Vec::new()),
        }
    }

    pub(crate) fn push(&self) -> u64 {
        let id = self.next_id.get();
        self.next_id.set(id.wrapping_add(1));
        self.frames.borrow_mut().push((id, Vec::new()));
        id
    }

    pub(crate) fn track_tensor(&self, slot: &VarSlot<B>, kept: &Rc<Cell<bool>>) {
        if let Some((_, entries)) = self.frames.borrow_mut().last_mut() {
            entries.push((Rc::clone(slot), Rc::clone(kept)));
        }
    }

    pub(crate) fn release_frame(&self, frame_id: u64, device: &Device<B>) {
        let removed = {
            let mut frames = self.frames.borrow_mut();
            frames
                .iter()
                .rposition(|(id, _)| *id == frame_id)
                .map(|idx| frames.remove(idx).1)
        };
        if let Some(entries) = removed {
            for (slot, kept) in entries {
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

/// Context manager object returned by `tensa.scope()` with [`Drop`] recovery.
pub(crate) struct PyScopeCtx<B: PrimBackend> {
    pub(crate) frame_id: Cell<Option<u64>>,
    pub(crate) tracker: Rc<ScopeTracker<B>>,
    pub(crate) device: Device<B>,
}

impl<B: PrimBackend> Drop for PyScopeCtx<B> {
    fn drop(&mut self) {
        if let Some(id) = self.frame_id.take() {
            self.tracker.release_frame(id, &self.device);
        }
    }
}

/// Context manager object returned by `tensa.no_grad()` with [`Drop`] recovery.
pub(crate) struct PyNoGradCtx {
    pub(crate) prev_enabled: Cell<bool>,
    pub(crate) active: Cell<bool>,
}

impl Drop for PyNoGradCtx {
    fn drop(&mut self) {
        if self.active.replace(false) {
            set_grad_enabled(self.prev_enabled.get());
        }
    }
}

#[derive(Debug, Clone)]
struct AllowedRoot {
    raw: PathBuf,
    canon: PathBuf,
}

/// Path-traversal and symlink-safe filesystem allowlist for `tensa.load_*` / `save_*` / `Session`
/// / sandboxed `import`, enforcing strict separation between read-only, read-write, and
/// import-only roots.
#[derive(Debug, Clone)]
pub(crate) struct FsSandbox {
    read_roots: Vec<AllowedRoot>,
    write_roots: Vec<AllowedRoot>,
    import_roots: Vec<AllowedRoot>,
}

impl FsSandbox {
    /// Builds a sandbox over `read_only_dirs` (read-only), `write_dirs` (read + write), and
    /// `import_only_dirs` (`.py` imports only; never grants `load_*`/`Session` data access).
    ///
    /// - If both `read_only_dirs` and `write_dirs` are empty, authorizes CWD for both reading and
    ///   writing.
    /// - If only `read_only_dirs` is non-empty, writing is completely disabled.
    /// - Every explicitly listed directory must exist and be a directory.
    #[allow(clippy::disallowed_methods)]
    pub(crate) fn new(
        read_only_dirs: &[PathBuf],
        write_dirs: &[PathBuf],
        import_only_dirs: &[PathBuf],
    ) -> Result<Self, String> {
        let cwd = std::env::current_dir()
            .map_err(|e| format!("failed to resolve current working directory: {e}"))?;
        let resolve_dir = |r: &PathBuf| -> Result<AllowedRoot, String> {
            let raw = if r.is_absolute() {
                r.clone()
            } else {
                cwd.join(r)
            };
            let canon = std::fs::canonicalize(&raw)
                .map_err(|e| format!("authorized directory `{}` is invalid: {e}", r.display()))?;
            if !canon.is_dir() {
                return Err(format!(
                    "authorized path `{}` is not a directory",
                    r.display()
                ));
            }
            Ok(AllowedRoot {
                raw: Self::normalize_lexical(&raw),
                canon,
            })
        };

        let mut import_roots = Vec::with_capacity(import_only_dirs.len());
        for d in import_only_dirs {
            if let Ok(root) = resolve_dir(d)
                && root.canon.parent().is_some()
            {
                // Never auto-authorize filesystem root `/` for imports.
                import_roots.push(root);
            }
        }

        if read_only_dirs.is_empty() && write_dirs.is_empty() {
            let canon = std::fs::canonicalize(&cwd)
                .map_err(|e| format!("failed to canonicalize CWD `{}`: {e}", cwd.display()))?;
            let root = AllowedRoot {
                raw: Self::normalize_lexical(&cwd),
                canon,
            };
            import_roots.push(root.clone());
            return Ok(Self {
                read_roots: vec![root.clone()],
                write_roots: vec![root],
                import_roots,
            });
        }

        let mut write_roots = Vec::with_capacity(write_dirs.len());
        let mut read_roots = Vec::with_capacity(write_dirs.len() + read_only_dirs.len());
        for d in write_dirs {
            let root = resolve_dir(d)?;
            write_roots.push(root.clone());
            read_roots.push(root.clone());
            import_roots.push(root);
        }
        for d in read_only_dirs {
            let root = resolve_dir(d)?;
            read_roots.push(root.clone());
            import_roots.push(root);
        }
        Ok(Self {
            read_roots,
            write_roots,
            import_roots,
        })
    }

    fn normalize_lexical(p: &Path) -> PathBuf {
        let mut norm = PathBuf::new();
        for comp in p.components() {
            if !matches!(comp, Component::CurDir) {
                norm.push(comp);
            }
        }
        norm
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

    fn candidate_in(roots: &[AllowedRoot], validated: PathBuf) -> Option<PathBuf> {
        if validated.is_absolute() {
            Some(validated)
        } else {
            roots.first().map(|r| r.canon.join(validated))
        }
    }

    fn is_within(roots: &[AllowedRoot], canon: &Path) -> bool {
        roots.iter().any(|root| canon.starts_with(&root.canon))
    }

    /// Rebases `candidate` onto its matching canonical root (handling OS-level parent symlinks
    /// like `/var` -> `/private/var` on macOS while still blocking all symlinks inside the root).
    fn rebase_to_matching_root(
        roots: &[AllowedRoot],
        candidate: &Path,
    ) -> Option<(PathBuf, PathBuf)> {
        let norm = Self::normalize_lexical(candidate);
        for root in roots {
            if let Ok(rel) = norm.strip_prefix(&root.canon) {
                return Some((root.canon.clone(), root.canon.join(rel)));
            }
            if let Ok(rel) = norm.strip_prefix(&root.raw) {
                return Some((root.canon.clone(), root.canon.join(rel)));
            }
        }
        None
    }

    /// Resolves a relative `.py` module path for sandboxed `import` across all authorized import
    /// roots (`import_only_dirs ∪ read_roots`), rejecting symlinks, path traversal, absolute
    /// paths, and non-`.py` files.
    #[allow(clippy::disallowed_methods)]
    pub(crate) fn resolve_import_py(&self, rel_path: &str) -> Option<PathBuf> {
        if !rel_path.ends_with(".py") {
            return None;
        }
        let p = Self::validate_raw_path(rel_path).ok()?;
        if p.is_absolute() {
            return None;
        }
        for root in &self.import_roots {
            let candidate = root.canon.join(&p);
            if self
                .reject_symlinks_under_root(&root.canon, &candidate)
                .is_err()
            {
                continue;
            }
            if let Ok(canon) = std::fs::canonicalize(&candidate)
                && canon.starts_with(&root.canon)
                && canon.is_file()
            {
                return Some(canon);
            }
        }
        None
    }

    /// Rejects any symlink along the path components starting from an authorized root (including
    /// dangling symlinks and the target leaf itself).
    #[allow(clippy::disallowed_methods)]
    fn reject_symlinks_under_root(&self, root: &Path, full: &Path) -> Result<(), PyCallbackError> {
        let rel = full
            .strip_prefix(root)
            .map_err(|_| PyCallbackError::value_error("path is outside authorized directories"))?;
        let mut cur = root.to_path_buf();
        for comp in rel.components() {
            match comp {
                Component::CurDir => continue,
                Component::Normal(part) => {
                    cur.push(part);
                    match std::fs::symlink_metadata(&cur) {
                        Ok(meta) => {
                            if meta.file_type().is_symlink() {
                                return Err(PyCallbackError::value_error(format!(
                                    "symlink traversal is forbidden: `{}`",
                                    cur.display()
                                )));
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            break;
                        }
                        Err(e) => {
                            return Err(PyCallbackError::runtime_error(format!(
                                "failed to inspect path metadata: {e}"
                            )));
                        }
                    }
                }
                _ => {
                    return Err(PyCallbackError::value_error("unsupported path component"));
                }
            }
        }
        Ok(())
    }

    /// Resolves an existing file or directory path for reading, enforcing allowlist containment
    /// without acting as a file-existence oracle for unauthorized directories.
    ///
    /// For relative paths, searches every authorized read root (`write_roots ∪ read_only_dirs`)
    /// so `--read-dir ./data --write-dir ./out` resolves `load_json("train.json")` cleanly.
    #[allow(clippy::disallowed_methods)]
    pub(crate) fn resolve_read(&self, raw: &str) -> Result<PathBuf, PyCallbackError> {
        let p = Self::validate_raw_path(raw)?;
        if !p.is_absolute() {
            if self.read_roots.is_empty() {
                return Err(PyCallbackError::permission_error(format!(
                    "path `{raw}` is outside authorized read directories (pass --read-dir or \
                     --allow-dir)"
                )));
            }
            let mut last_err: Option<PyCallbackError> = None;
            for root in &self.read_roots {
                let candidate = root.canon.join(&p);
                self.reject_symlinks_under_root(&root.canon, &candidate)?;
                match std::fs::canonicalize(&candidate) {
                    Ok(canon) if canon.starts_with(&root.canon) => return Ok(canon),
                    Ok(_) => {
                        return Err(PyCallbackError::permission_error(format!(
                            "path `{raw}` escaped authorized read directories"
                        )));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        last_err = Some(PyCallbackError::runtime_error(format!(
                            "cannot resolve path `{raw}`: {e}"
                        )));
                    }
                    Err(e) => {
                        return Err(PyCallbackError::runtime_error(format!(
                            "cannot resolve path `{raw}`: {e}"
                        )));
                    }
                }
            }
            return Err(last_err.unwrap_or_else(|| {
                PyCallbackError::runtime_error(format!("cannot resolve path `{raw}`: not found"))
            }));
        }

        let (root, rebased) =
            Self::rebase_to_matching_root(&self.read_roots, &p).ok_or_else(|| {
                PyCallbackError::permission_error(format!(
                    "path `{raw}` is outside authorized read directories (pass --read-dir or \
                     --allow-dir)"
                ))
            })?;
        self.reject_symlinks_under_root(&root, &rebased)?;
        let canon = std::fs::canonicalize(&rebased).map_err(|e| {
            PyCallbackError::runtime_error(format!("cannot resolve path `{raw}`: {e}"))
        })?;
        if !Self::is_within(&self.read_roots, &canon) {
            return Err(PyCallbackError::permission_error(format!(
                "path `{raw}` is outside authorized read directories (pass --read-dir or \
                 --allow-dir)"
            )));
        }
        Ok(canon)
    }

    /// Pre-checks that `raw` is a valid path inside an authorized write root (without creating any
    /// directories yet), so expensive serialization/D2H work can fail fast on unauthorized paths.
    pub(crate) fn check_write_path_authorized(&self, raw: &str) -> Result<(), PyCallbackError> {
        let p = Self::validate_raw_path(raw)?;
        let candidate = Self::candidate_in(&self.write_roots, p).ok_or_else(|| {
            PyCallbackError::permission_error(format!(
                "write path `{raw}` is forbidden (sandbox has no authorized write directories; \
                 pass --write-dir or --allow-dir)"
            ))
        })?;
        let (root, rebased) = Self::rebase_to_matching_root(&self.write_roots, &candidate)
            .ok_or_else(|| {
                PyCallbackError::permission_error(format!(
                    "write path `{raw}` is outside authorized write directories (pass --write-dir \
                     or --allow-dir to grant write access)"
                ))
            })?;
        self.reject_symlinks_under_root(&root, &rebased)?;
        Ok(())
    }

    /// Resolves and validates a target file path for writing (creating missing parent directories
    /// strictly inside an authorized write root, rejecting read-only roots and symlinks).
    #[allow(clippy::disallowed_methods)]
    pub(crate) fn resolve_write_file(&self, raw: &str) -> Result<PathBuf, PyCallbackError> {
        let p = Self::validate_raw_path(raw)?;
        let candidate = Self::candidate_in(&self.write_roots, p).ok_or_else(|| {
            PyCallbackError::permission_error(format!(
                "write path `{raw}` is forbidden (sandbox has no authorized write directories; \
                 pass --write-dir or --allow-dir)"
            ))
        })?;
        let (root, rebased) = Self::rebase_to_matching_root(&self.write_roots, &candidate)
            .ok_or_else(|| {
                PyCallbackError::permission_error(format!(
                    "write path `{raw}` is outside authorized write directories (pass --write-dir \
                     or --allow-dir to grant write access)"
                ))
            })?;
        self.reject_symlinks_under_root(&root, &rebased)?;
        let file_name = rebased
            .file_name()
            .ok_or_else(|| PyCallbackError::value_error("write path must include a file name"))?
            .to_owned();
        let parent = rebased
            .parent()
            .ok_or_else(|| PyCallbackError::value_error("write path must have a parent dir"))?;
        std::fs::create_dir_all(parent).map_err(|e| {
            PyCallbackError::runtime_error(format!("failed to create parent directory: {e}"))
        })?;
        let canon_parent = std::fs::canonicalize(parent).map_err(|e| {
            PyCallbackError::runtime_error(format!("cannot canonicalize parent dir: {e}"))
        })?;
        if !Self::is_within(&self.write_roots, &canon_parent) {
            return Err(PyCallbackError::permission_error(format!(
                "write path `{raw}` is outside authorized write directories"
            )));
        }
        let target = canon_parent.join(file_name);
        if let Ok(meta) = std::fs::symlink_metadata(&target)
            && meta.file_type().is_symlink()
        {
            return Err(PyCallbackError::value_error(format!(
                "refusing to write through symlink `{raw}`"
            )));
        }
        Ok(target)
    }

    /// Resolves and validates a target directory path for writing (supports `.` and authorized
    /// write root directories directly, rejecting read-only roots and symlinks).
    #[allow(clippy::disallowed_methods)]
    pub(crate) fn resolve_write_dir(&self, raw: &str) -> Result<PathBuf, PyCallbackError> {
        let p = Self::validate_raw_path(raw)?;
        let candidate = Self::candidate_in(&self.write_roots, p).ok_or_else(|| {
            PyCallbackError::permission_error(format!(
                "output directory `{raw}` is forbidden (sandbox has no authorized write \
                 directories; pass --write-dir or --allow-dir)"
            ))
        })?;
        let (root, rebased) = Self::rebase_to_matching_root(&self.write_roots, &candidate)
            .ok_or_else(|| {
                PyCallbackError::permission_error(format!(
                    "output directory `{raw}` is outside authorized write directories (pass \
                     --write-dir or --allow-dir to grant write access)"
                ))
            })?;
        self.reject_symlinks_under_root(&root, &rebased)?;
        std::fs::create_dir_all(&rebased).map_err(|e| {
            PyCallbackError::runtime_error(format!("failed to create output directory: {e}"))
        })?;
        let canon = std::fs::canonicalize(&rebased).map_err(|e| {
            PyCallbackError::runtime_error(format!("cannot canonicalize output directory: {e}"))
        })?;
        if !Self::is_within(&self.write_roots, &canon) {
            return Err(PyCallbackError::permission_error(format!(
                "output directory `{raw}` escaped authorized write directories"
            )));
        }
        Ok(canon)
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
    pub(crate) autocast: PyTypeHandle,
    pub(crate) audit_sync: PyTypeHandle,
    pub(crate) audit_sync_view: PyTypeHandle,
    pub(crate) grad_scaler: PyTypeHandle,
    pub(crate) step_runner: PyTypeHandle,
}

/// Shared single-thread runtime state held by all Python closures in one VM.
pub(crate) struct ScriptRuntime<B: JitBackend + TrainBackend + 'static> {
    pub(crate) device: Device<B>,
    pub(crate) device_name: &'static str,
    pub(crate) scopes: Rc<ScopeTracker<B>>,
    pub(crate) sandbox: FsSandbox,
    pub(crate) types: ScriptTypes,
    pub(crate) jit: JitCompiler<B>,
    pub(crate) active_trace: RefCell<Option<Rc<RefCell<Option<GraphBuilder>>>>>,
    pub(crate) max_vram_bytes: usize,
    pub(crate) started_at: Instant,
}

impl<B: JitBackend + TrainBackend + 'static> ScriptRuntime<B> {
    /// Checks whether allocating `requested_bytes` on the compute device would exceed
    /// `max_vram_bytes` (attempting deferred buffer reclamation first).
    pub(crate) fn check_vram_budget(&self, requested_bytes: usize) -> Result<(), PyCallbackError> {
        if self.max_vram_bytes == 0 {
            return Ok(());
        }
        let live = self.device.allocator_stats().live_bytes;
        if live.saturating_add(requested_bytes) > self.max_vram_bytes {
            let _ = self.device.reclaim_deferred();
            let live_after = self.device.allocator_stats().live_bytes;
            if live_after.saturating_add(requested_bytes) > self.max_vram_bytes {
                return Err(PyCallbackError::memory_error(format!(
                    "device VRAM budget exceeded: live={live_after}B + \
                     requested={requested_bytes}B > limit={}B (adjust --max-vram-mb)",
                    self.max_vram_bytes
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn check_shape_vram(
        &self,
        shape: &[usize],
        elem_bytes: usize,
    ) -> Result<(), PyCallbackError> {
        if self.max_vram_bytes == 0 {
            return Ok(());
        }
        let mut numel = 1usize;
        for &d in shape {
            numel = numel
                .checked_mul(d)
                .ok_or_else(|| PyCallbackError::memory_error("tensor element count overflow"))?;
        }
        let bytes = numel
            .checked_mul(elem_bytes)
            .ok_or_else(|| PyCallbackError::memory_error("tensor byte size overflow"))?;
        self.check_vram_budget(bytes)
    }
    pub(crate) fn wrap_var(&self, var: Variable<B>) -> PyReturn {
        PyReturn::userdata(self.types.tensor, TrackedTensor::new(var, &self.scopes))
    }

    pub(crate) fn wrap_param(&self, param: Parameter<B>) -> PyReturn {
        PyReturn::userdata(self.types.param, PyParam { param })
    }

    pub(crate) fn is_tensor_like(&self, arg: &PyArg<'_>) -> bool {
        arg.is_type(self.types.tensor) || arg.is_type(self.types.param)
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

/// Converts any Display error into a Python `MemoryError` (for VRAM budget exhaustion) or
/// `RuntimeError`.
pub(crate) fn map_err(e: impl std::fmt::Display) -> PyCallbackError {
    let msg = e.to_string();
    if msg.contains("device VRAM budget exceeded") {
        PyCallbackError::memory_error(msg)
    } else {
        PyCallbackError::runtime_error(msg)
    }
}

/// Parses a Python dtype string (`"f32"`, `"bf16"`, `"fp16"`, etc.) into [`DType`].
pub(crate) fn parse_dtype_str(spec: &str) -> Result<DType, PyCallbackError> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "f32" | "fp32" | "float32" | "float" => Ok(DType::F32),
        "bf16" | "bfloat16" => Ok(DType::BF16),
        "fp16" | "f16" | "float16" | "half" => Ok(DType::F16),
        other => Err(PyCallbackError::value_error(format!(
            "unsupported dtype `{other}` (expected 'f32', 'bf16', or 'fp16')"
        ))),
    }
}

/// Formats a [`DType`] as a concise lowercase string matching `parse_dtype_str`.
pub(crate) fn dtype_name(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "f32",
        DType::BF16 => "bf16",
        DType::F16 => "fp16",
        DType::F8E4M3 => "fp8",
        DType::U32 => "u32",
        DType::I32 => "i32",
        DType::U8 => "u8",
        _ => "other",
    }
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

/// Recursively parses a Python scalar or nested `list`/`tuple` of floats into `(flat_f32, shape)`,
/// bounded by recursion depth and element count against cyclic or aliased list DoS.
pub(crate) fn parse_nested_f32(arg: &PyArg<'_>) -> Result<(Vec<f32>, Vec<usize>), PyCallbackError> {
    if arg.is_float() || arg.is_int() {
        return Ok((vec![arg.as_float()? as f32], vec![1]));
    }
    let mut flat = Vec::new();
    let shape = parse_nested_rec(arg, &mut flat, 0)?;
    Ok((flat, shape))
}

fn parse_nested_rec(
    arg: &PyArg<'_>,
    out: &mut Vec<f32>,
    depth: usize,
) -> Result<Vec<usize>, PyCallbackError> {
    if depth >= MAX_NESTED_DEPTH {
        return Err(PyCallbackError::value_error(format!(
            "tensor() nesting depth exceeds safety limit ({MAX_NESTED_DEPTH})"
        )));
    }
    let items = arg.as_seq()?;
    if items.is_empty() {
        return Err(PyCallbackError::value_error(
            "empty sequences are not supported in tensor()",
        ));
    }
    let first = &items[0];
    if first.is_float() || first.is_int() {
        if out.len().saturating_add(items.len()) > MAX_TENSOR_INIT_ELEMS {
            return Err(PyCallbackError::value_error(format!(
                "tensor() element count exceeds safety limit ({MAX_TENSOR_INIT_ELEMS})"
            )));
        }
        for item in &items {
            out.push(item.as_float()? as f32);
        }
        Ok(vec![items.len()])
    } else {
        let mut expected_sub: Option<Vec<usize>> = None;
        for item in &items {
            let sub = parse_nested_rec(item, out, depth + 1)?;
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

/// Recursively parses a Python nested `list`/`tuple` of integers into `(flat_i32, shape)`,
/// bounded by recursion depth and element count.
pub(crate) fn parse_nested_i32(arg: &PyArg<'_>) -> Result<(Vec<i32>, Vec<usize>), PyCallbackError> {
    if arg.is_int() {
        let v = i32::try_from(arg.as_int()?)
            .map_err(|_| PyCallbackError::value_error("integer out of i32 range"))?;
        return Ok((vec![v], vec![1]));
    }
    let mut flat = Vec::new();
    let shape = parse_nested_i32_rec(arg, &mut flat, 0)?;
    Ok((flat, shape))
}

fn parse_nested_i32_rec(
    arg: &PyArg<'_>,
    out: &mut Vec<i32>,
    depth: usize,
) -> Result<Vec<usize>, PyCallbackError> {
    if depth >= MAX_NESTED_DEPTH {
        return Err(PyCallbackError::value_error(format!(
            "index nesting depth exceeds safety limit ({MAX_NESTED_DEPTH})"
        )));
    }
    let items = arg.as_seq()?;
    if items.is_empty() {
        return Err(PyCallbackError::value_error("empty index sequence"));
    }
    if items[0].is_int() {
        if out.len().saturating_add(items.len()) > MAX_TENSOR_INIT_ELEMS {
            return Err(PyCallbackError::value_error(format!(
                "index element count exceeds safety limit ({MAX_TENSOR_INIT_ELEMS})"
            )));
        }
        for item in &items {
            let v = i32::try_from(item.as_int()?)
                .map_err(|_| PyCallbackError::value_error("integer out of i32 range"))?;
            out.push(v);
        }
        Ok(vec![items.len()])
    } else {
        let mut expected_sub: Option<Vec<usize>> = None;
        for item in &items {
            let sub = parse_nested_i32_rec(item, out, depth + 1)?;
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

/// Converts a flat `f32` buffer and `dims` into nested Python `list`s (zero-dim safe).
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
    if stride == 0 {
        let mut rows = Vec::with_capacity(dims[0]);
        for _ in 0..dims[0] {
            rows.push(flat_to_py_list(&[], &dims[1..]));
        }
        return PyReturn::List(rows);
    }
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
