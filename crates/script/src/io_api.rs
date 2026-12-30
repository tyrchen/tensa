//! Sandboxed JSON, JSONL, and HuggingFace Safetensors I/O bindings (`clade:DES-575`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    io::{Read, Write},
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_autograd::Variable;
use tensa_graph::JitBackend;
use tensa_ops::TrainBackend;
use tensa_pocketpy_sys::{PyCallbackError, PyModuleHandle, PyReturn, PyVm};
use tensa_tensor::Tensor;

use crate::runtime::{
    MAX_IO_FILE_BYTES, ScriptRuntime, json_to_py_return, map_err, py_val_to_json,
};

#[allow(clippy::disallowed_types)] // Synchronous bounded script I/O without a Tokio runtime.
fn read_bounded_bytes(path: &std::path::Path) -> Result<Vec<u8>, PyCallbackError> {
    let file = std::fs::File::open(path).map_err(map_err)?;
    let mut buf = Vec::new();
    file.take(MAX_IO_FILE_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(map_err)?;
    if buf.len() as u64 > MAX_IO_FILE_BYTES {
        return Err(PyCallbackError::value_error(format!(
            "file exceeds {MAX_IO_FILE_BYTES}-byte safety cap"
        )));
    }
    Ok(buf)
}

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Writes `bytes` atomically via a sibling hidden temporary file + `sync_all` + `rename` so an
/// interruption or watchdog abort never leaves a truncated/corrupt checkpoint on disk.
#[allow(clippy::disallowed_types, clippy::disallowed_methods)] // Synchronous script I/O without Tokio.
fn write_all_bytes(path: &std::path::Path, bytes: &[u8]) -> Result<(), PyCallbackError> {
    let parent = path
        .parent()
        .ok_or_else(|| PyCallbackError::value_error("target write path has no parent directory"))?;
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".tensa-tmp-{}-{seq}", std::process::id()));

    let write_res = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(map_err(err));
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(map_err(err));
    }
    Ok(())
}

/// Registers sandboxed `load_json`, `save_json`, `load_jsonl`, `save_jsonl`, `load_safetensors`,
/// and `save_safetensors` onto `module`.
pub(crate) fn bind_io_api<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    // --- JSON ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "load_json(path)", move |args| {
            let path = rt.sandbox.resolve_read(args[0].as_str()?)?;
            let bytes = read_bounded_bytes(&path)?;
            let val: serde_json::Value = serde_json::from_slice(&bytes).map_err(map_err)?;
            Ok(json_to_py_return(val))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "save_json(path, obj, pretty=True)", move |args| {
            let raw_path = args[0].as_str()?;
            let val = py_val_to_json(args[1].to_val()?)?;
            let pretty = args[2].as_bool()?;
            let bytes = if pretty {
                serde_json::to_vec_pretty(&val).map_err(map_err)?
            } else {
                serde_json::to_vec(&val).map_err(map_err)?
            };
            let path = rt.sandbox.resolve_write_file(raw_path)?;
            write_all_bytes(&path, &bytes)?;
            Ok(PyReturn::None)
        })?;
    }

    // --- JSONL ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "load_jsonl(path, max_rows=0)", move |args| {
            let path = rt.sandbox.resolve_read(args[0].as_str()?)?;
            let max_rows = usize::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("max_rows must be >= 0"))?;
            let bytes = read_bounded_bytes(&path)?;
            let text = std::str::from_utf8(&bytes)
                .map_err(|_| PyCallbackError::value_error("JSONL file is not valid UTF-8"))?;
            let mut rows = Vec::new();
            for (idx, line) in text.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
                    PyCallbackError::value_error(format!("invalid JSON on line {}: {e}", idx + 1))
                })?;
                rows.push(json_to_py_return(val));
                if max_rows > 0 && rows.len() >= max_rows {
                    break;
                }
            }
            Ok(PyReturn::List(rows))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "save_jsonl(path, rows)", move |args| {
            let raw_path = args[0].as_str()?;
            let seq = args[1].as_seq()?;
            let mut out = String::new();
            for item in seq {
                let val = py_val_to_json(item.to_val()?)?;
                let line = serde_json::to_string(&val).map_err(map_err)?;
                out.push_str(&line);
                out.push('\n');
            }
            let path = rt.sandbox.resolve_write_file(raw_path)?;
            write_all_bytes(&path, out.as_bytes())?;
            Ok(PyReturn::None)
        })?;
    }

    // --- Safetensors ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "save_safetensors(path, state_dict)", move |args| {
            let raw_path = args[0].as_str()?;
            rt.sandbox.check_write_path_authorized(raw_path)?;
            let entries = args[1].as_dict_entries()?;
            let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
            for (name, val) in entries {
                let var = rt.extract_var(&val)?;
                let dims = var.dims().to_vec();
                let floats = var.data().to_vec_f32().map_err(map_err)?;
                let mut bytes = Vec::with_capacity(floats.len() * 4);
                for f in floats {
                    bytes.extend_from_slice(&f.to_le_bytes());
                }
                owned.insert(name, (dims, bytes));
            }
            let views: BTreeMap<&str, TensorView<'_>> = owned
                .iter()
                .map(|(k, (shape, bytes))| {
                    TensorView::new(StDtype::F32, shape.clone(), bytes)
                        .map(|v| (k.as_str(), v))
                        .map_err(map_err)
                })
                .collect::<Result<_, _>>()?;
            let serialized = safetensors::serialize(views, None).map_err(map_err)?;
            let path = rt.sandbox.resolve_write_file(raw_path)?;
            write_all_bytes(&path, &serialized)?;
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "load_safetensors(path)", move |args| {
            let path = rt.sandbox.resolve_read(args[0].as_str()?)?;
            let bytes = read_bounded_bytes(&path)?;
            let st = SafeTensors::deserialize(&bytes).map_err(map_err)?;
            let mut entries = Vec::new();
            for name in st.names() {
                let view = st.tensor(name).map_err(map_err)?;
                let shape = view.shape().to_vec();
                let raw = view.data();
                let floats: Vec<f32> = match view.dtype() {
                    StDtype::F32 => raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect(),
                    StDtype::BF16 => raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&c| bf16::from_le_bytes(c).to_f32())
                        .collect(),
                    StDtype::F16 => raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&c| f16::from_le_bytes(c).to_f32())
                        .collect(),
                    other => {
                        return Err(PyCallbackError::value_error(format!(
                            "unsupported safetensors dtype {other:?} for tensor `{name}`"
                        )));
                    }
                };
                rt.check_vram_budget(floats.len().saturating_mul(4))?;
                let t = Tensor::from_slice_f32(&rt.device, &floats, shape).map_err(map_err)?;
                entries.push((name.to_owned(), rt.wrap_var(Variable::constant(t))));
            }
            Ok(PyReturn::Dict(entries))
        })?;
    }

    Ok(())
}
