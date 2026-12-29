//! Pure-Rust MIL 1.3 text program & 64-byte-aligned weight blob writer for direct
//! `_ANEInMemoryModel` compilation on Apple Silicon.
//!
//! Emits multi-procedure `program(1.3)` MIL text and BLAKE3-deduplicated `weights/w.bin` blobs
//! with zero Python and zero Core ML protobuf dependencies.

use std::collections::HashMap;

use half::f16;

/// MIL tensor element data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Dtype {
    /// Boolean scalar/tensor.
    Bool = 1,
    /// UTF-8 string scalar/tensor.
    String = 2,
    /// IEEE 754 binary16.
    Fp16 = 10,
    /// Two's-complement signed 8-bit integer.
    Int8 = 21,
    /// Signed 32-bit integer.
    Int32 = 23,
    /// Two's-complement signed 4-bit integer (low nibble first).
    Int4 = 25,
    /// Unsigned 4-bit integer (low nibble first).
    Uint4 = 35,
}

impl Dtype {
    fn blob_code(self) -> Result<u32, String> {
        match self {
            Self::Fp16 => Ok(1),
            Self::Int8 => Ok(4),
            Self::Int4 => Ok(8),
            Self::Uint4 => Ok(11),
            other => Err(format!("unsupported weight.bin dtype: {other:?}")),
        }
    }

    const fn mil_name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::String => "string",
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Int32 => "int32",
            Self::Int4 => "int4",
            Self::Uint4 => "uint4",
        }
    }
}

/// SSA tensor handle inside a [`MilBuilder`] graph.
#[derive(Debug, Clone)]
pub struct Var {
    /// Unique SSA identifier.
    pub name: String,
    /// Static tensor shape.
    pub shape: Vec<usize>,
    /// Element data type.
    pub dtype: Dtype,
}

struct BlobWriter {
    count: u32,
    data: Vec<u8>,
}

impl BlobWriter {
    fn new() -> Self {
        Self {
            count: 0,
            data: vec![0u8; 64],
        }
    }

    fn push(&mut self, dtype: Dtype, bytes: &[u8]) -> Result<u64, String> {
        let blob_dtype = dtype.blob_code()?;
        let hdr_off = self.data.len();
        debug_assert!(hdr_off.is_multiple_of(64));
        let data_off = hdr_off + 64;
        let mut hdr = [0u8; 64];
        hdr[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        hdr[4..8].copy_from_slice(&blob_dtype.to_le_bytes());
        let len_u32 =
            u32::try_from(bytes.len()).map_err(|_| "weight blob exceeds u32".to_string())?;
        hdr[8..12].copy_from_slice(&len_u32.to_le_bytes());
        hdr[16..24].copy_from_slice(&(data_off as u64).to_le_bytes());
        self.data.extend_from_slice(&hdr);
        self.data.extend_from_slice(bytes);
        let pad = (64 - (bytes.len() % 64)) % 64;
        self.data.resize(self.data.len() + pad, 0);
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| "too many weight blobs".to_string())?;
        Ok(hdr_off as u64)
    }

    fn finish(mut self) -> Vec<u8> {
        self.data[0..4].copy_from_slice(&self.count.to_le_bytes());
        self.data[4..8].copy_from_slice(&2u32.to_le_bytes());
        self.data
    }
}

/// Text-mode MIL 1.3 function ready to merge into a multi-procedure `_ANEInMemoryModel`.
#[derive(Debug, Clone)]
pub struct MilTextFunc {
    /// Function identifier (`func <name><ios18>(...)`).
    pub name: String,
    /// Input tensor channels (`[1, in_channels, 1, seq_len]`).
    pub in_channels: usize,
    /// Output tensor channels (`[1, out_channels, 1, seq_len]`).
    pub out_channels: usize,
    /// Sequence width (`[1, ch, 1, seq_len]`).
    pub seq_len: usize,
    /// Body text containing `@@OFF_<i>@@` blob-offset placeholders.
    pub body: String,
    /// Raw weight blobs referenced by `@@OFF_<i>@@`.
    pub blobs: Vec<(Dtype, Vec<u8>)>,
}

/// Merged multi-procedure MIL 1.3 program and single 64-byte-aligned weight blob.
#[derive(Debug)]
pub struct MilTextProgram {
    /// Complete `program(1.3)` MIL text.
    pub mil_text: String,
    /// Merged `weights/w.bin` (empty if no blobs).
    pub weights_bin: Vec<u8>,
    /// Number of procedures (`func` entries).
    pub proc_count: usize,
}

fn fmt_shape(shape: &[usize]) -> String {
    let mut s = String::from("[");
    for (i, d) in shape.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&d.to_string());
    }
    s.push(']');
    s
}

fn fmt_f16_literal(v: f32) -> Result<String, String> {
    let f = f16::from_f32(v).to_f32();
    if !f.is_finite() {
        return Err(format!("non-finite fp16 literal: {v}"));
    }
    if f == 0.0 {
        return Ok("0.0".to_string());
    }
    Ok(format!("{f:?}"))
}

fn fmt_i32_vec(vals: &[i32]) -> String {
    let mut s = String::from("[");
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&v.to_string());
    }
    s.push(']');
    s
}

fn esc_mil_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Merge one or more [`MilTextFunc`] entries into a single MIL 1.3 program,
/// deduplicating identical weight blobs via BLAKE3 to minimize RAM and disk.
///
/// # Errors
/// Returns an error if `funcs` is empty or blob offsets exceed `u32`.
pub fn merge_mil_text_program(funcs: &[MilTextFunc]) -> Result<MilTextProgram, String> {
    if funcs.is_empty() {
        return Err("merge_mil_text_program requires at least one function".into());
    }
    let mut writer = BlobWriter::new();
    let mut dedup: HashMap<[u8; 32], u64> = HashMap::new();
    let mut mil = String::from(
        "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \
         \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremlc-targeted-os\", \
         \"macOS\"}, {\"coremlc-targeted-os-version\", \"15.0\"}})]\n{\n",
    );
    for f in funcs {
        let mut offsets = Vec::with_capacity(f.blobs.len());
        for (dt, bytes) in &f.blobs {
            let mut h = blake3::Hasher::new();
            h.update(&[(*dt as u32) as u8]);
            h.update(bytes);
            let key = *h.finalize().as_bytes();
            let off = if let Some(&prev) = dedup.get(&key) {
                prev
            } else {
                let off = writer.push(*dt, bytes)?;
                dedup.insert(key, off);
                off
            };
            offsets.push(off);
        }
        let mut body = String::with_capacity(f.body.len() + 64);
        let mut rest = f.body.as_str();
        while let Some(pos) = rest.find("@@OFF_") {
            body.push_str(&rest[..pos]);
            let after = &rest[pos + 6..];
            let end = after
                .find("@@")
                .ok_or_else(|| "unterminated blob placeholder".to_string())?;
            let idx: usize = after[..end]
                .parse()
                .map_err(|_| format!("invalid blob placeholder index: {}", &after[..end]))?;
            let off = offsets
                .get(idx)
                .ok_or_else(|| format!("blob placeholder {idx} out of range"))?;
            body.push_str(&off.to_string());
            rest = &after[end + 2..];
        }
        body.push_str(rest);
        mil.push_str(&body);
    }
    mil.push_str("}\n");
    let weights_bin = if writer.count == 0 {
        Vec::new()
    } else {
        writer.finish()
    };
    Ok(MilTextProgram {
        mil_text: mil,
        weights_bin,
        proc_count: funcs.len(),
    })
}

/// Builder for a single MIL 1.3 text procedure targeting direct `_ANEInMemoryModel` execution.
#[derive(Debug)]
pub struct MilBuilder {
    in_name: String,
    in_shape: Vec<usize>,
    seq_len: usize,
    next_id: usize,
    prefix: String,
    lines: String,
    blobs: Vec<(Dtype, Vec<u8>)>,
}

impl MilBuilder {
    /// Start a new MIL 1.3 text graph with FP16 input `x` of shape `[1, channels, 1, seq_len]`
    /// and unique SSA/op prefix `prefix`.
    #[must_use]
    pub fn new_text(channels: usize, seq_len: usize, prefix: &str) -> (Self, Var) {
        let in_shape = vec![1, channels, 1, seq_len];
        let x = Var {
            name: "x".to_string(),
            shape: in_shape.clone(),
            dtype: Dtype::Fp16,
        };
        (
            Self {
                in_name: "x".to_string(),
                in_shape,
                seq_len,
                next_id: 0,
                prefix: prefix.to_string(),
                lines: String::new(),
                blobs: Vec::new(),
            },
            x,
        )
    }

    fn fresh(&mut self, tag: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("{}{tag}_{id}", self.prefix)
    }

    fn push_blob(&mut self, dtype: Dtype, bytes: Vec<u8>) -> usize {
        let idx = self.blobs.len();
        self.blobs.push((dtype, bytes));
        idx
    }

    fn emit_const(&mut self, tag: &str, dtype: Dtype, shape: &[usize], val_expr: &str) -> Var {
        let name = self.fresh(tag);
        self.lines.push_str(&format!(
            "    tensor<{}, {}> {name} = const()[name = string(\"{name}\"), val = {val_expr}];\n",
            dtype.mil_name(),
            fmt_shape(shape),
        ));
        Var {
            name,
            shape: shape.to_vec(),
            dtype,
        }
    }

    fn c_str(&mut self, s: &str) -> String {
        self.emit_const(
            "cs",
            Dtype::String,
            &[],
            &format!("string(\"{}\")", esc_mil_str(s)),
        )
        .name
    }

    fn c_bool(&mut self, b: bool) -> String {
        self.emit_const("cb", Dtype::Bool, &[], &format!("bool({b})"))
            .name
    }

    fn c_i32(&mut self, n: i32) -> String {
        self.emit_const("ci", Dtype::Int32, &[], &format!("int32({n})"))
            .name
    }

    fn c_i32_vec(&mut self, vals: &[i32]) -> String {
        let expr = format!("tensor<int32, [{}]>({})", vals.len(), fmt_i32_vec(vals));
        self.emit_const("civ", Dtype::Int32, &[vals.len()], &expr)
            .name
    }

    fn push_op(&mut self, name: &str, out_shape: &[usize], op_type: &str, args: &str) {
        self.lines.push_str(&format!(
            "    tensor<fp16, {}> {name} = {op_type}({args})[name = string(\"{name}\")];\n",
            fmt_shape(out_shape),
        ));
    }

    /// Emit a scalar FP16 constant.
    pub fn f16_scalar(&mut self, val: f32) -> Var {
        let lit = fmt_f16_literal(val).unwrap_or_else(|_| "0.0".to_string());
        self.emit_const("cf", Dtype::Fp16, &[], &format!("fp16({lit})"))
    }

    /// Emit a constant FP16 tensor stored in `weights/w.bin`.
    ///
    /// # Errors
    /// Returns an error if the element count does not match `shape`.
    pub fn f16_const(&mut self, shape: &[usize], vals: &[f16]) -> Result<Var, String> {
        let expected: usize = shape.iter().product();
        if vals.len() != expected {
            return Err(format!(
                "f16_const length mismatch: {} vs {expected}",
                vals.len()
            ));
        }
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let bidx = self.push_blob(Dtype::Fp16, bytes);
        let expr = format!(
            "tensor<fp16, {}>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = \
             uint64(@@OFF_{bidx}@@)))",
            fmt_shape(shape),
        );
        Ok(self.emit_const("w", Dtype::Fp16, shape, &expr))
    }

    /// Emit `constexpr_blockwise_shift_scale` for signed INT8 weights with per-output-channel FP16
    /// scales (`[oc, 1, 1, 1]`).
    ///
    /// # Errors
    /// Returns an error if element or scale counts do not match `shape`.
    pub fn blockwise_int8_weight(
        &mut self,
        shape: &[usize],
        codes_i8: &[u8],
        scales_f16: &[f16],
    ) -> Result<Var, String> {
        let elems: usize = shape.iter().product();
        if codes_i8.len() != elems {
            return Err(format!(
                "int8 weight length mismatch: {} bytes for {elems} elements",
                codes_i8.len()
            ));
        }
        let scale_shape = vec![shape[0], 1, 1, 1];
        if scales_f16.len() != shape[0] {
            return Err("expected one scale per output channel".into());
        }
        let mut s_bytes = Vec::with_capacity(scales_f16.len() * 2);
        for &s in scales_f16 {
            s_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let name = self.fresh("q8w");
        let d_idx = self.push_blob(Dtype::Int8, codes_i8.to_vec());
        let s_idx = self.push_blob(Dtype::Fp16, s_bytes);
        let sh_s = fmt_shape(shape);
        let sc_s = fmt_shape(&scale_shape);
        self.lines.push_str(&format!(
            "    tensor<fp16, {sh_s}> {name} = constexpr_blockwise_shift_scale(data = \
             tensor<int8, {sh_s}>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = \
             uint64(@@OFF_{d_idx}@@))), scale = tensor<fp16, {sc_s}>(BLOBFILE(path = \
             string(\"@model_path/weights/w.bin\"), offset = uint64(@@OFF_{s_idx}@@))))[name = \
             string(\"{name}\")];\n",
        ));
        Ok(Var {
            name,
            shape: shape.to_vec(),
            dtype: Dtype::Fp16,
        })
    }

    fn unary(&mut self, op_type: &str, x: &Var) -> Var {
        let name = self.fresh(op_type);
        self.push_op(&name, &x.shape, op_type, &format!("x = {}", x.name));
        Var {
            name,
            shape: x.shape.clone(),
            dtype: Dtype::Fp16,
        }
    }

    fn unary_eps(&mut self, op_type: &str, x: &Var, eps: f32) -> Var {
        let ep = self.f16_scalar(eps);
        let name = self.fresh(op_type);
        self.push_op(
            &name,
            &x.shape,
            op_type,
            &format!("epsilon = {}, x = {}", ep.name, x.name),
        );
        Var {
            name,
            shape: x.shape.clone(),
            dtype: Dtype::Fp16,
        }
    }

    fn binary_broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
        let rank = a.len().max(b.len());
        let mut out = Vec::with_capacity(rank);
        for i in 0..rank {
            let da = if i < rank - a.len() {
                1
            } else {
                a[i - (rank - a.len())]
            };
            let db = if i < rank - b.len() {
                1
            } else {
                b[i - (rank - b.len())]
            };
            if da == db {
                out.push(da);
            } else if da == 1 {
                out.push(db);
            } else if db == 1 {
                out.push(da);
            } else {
                return Err(format!("incompatible broadcast shapes: {a:?} vs {b:?}"));
            }
        }
        Ok(out)
    }

    fn binary(&mut self, op_type: &str, x: &Var, y: &Var) -> Result<Var, String> {
        let shape = Self::binary_broadcast_shape(&x.shape, &y.shape)?;
        let name = self.fresh(op_type);
        self.push_op(
            &name,
            &shape,
            op_type,
            &format!("x = {}, y = {}", x.name, y.name),
        );
        Ok(Var {
            name,
            shape,
            dtype: Dtype::Fp16,
        })
    }

    /// Elementwise add.
    ///
    /// # Errors
    /// Returns an error if shapes cannot broadcast.
    pub fn add(&mut self, x: &Var, y: &Var) -> Result<Var, String> {
        self.binary("add", x, y)
    }

    /// Elementwise multiply.
    ///
    /// # Errors
    /// Returns an error if shapes cannot broadcast.
    pub fn mul(&mut self, x: &Var, y: &Var) -> Result<Var, String> {
        self.binary("mul", x, y)
    }

    /// Elementwise maximum.
    ///
    /// # Errors
    /// Returns an error if shapes cannot broadcast.
    pub fn maximum(&mut self, x: &Var, y: &Var) -> Result<Var, String> {
        self.binary("maximum", x, y)
    }

    /// Elementwise abs.
    pub fn abs(&mut self, x: &Var) -> Var {
        self.unary("abs", x)
    }

    /// Elementwise sigmoid.
    pub fn sigmoid(&mut self, x: &Var) -> Var {
        self.unary("sigmoid", x)
    }

    /// Elementwise inverse with explicit epsilon.
    pub fn inverse(&mut self, x: &Var, eps: f32) -> Var {
        self.unary_eps("inverse", x, eps)
    }

    /// Elementwise rsqrt with explicit epsilon.
    pub fn rsqrt(&mut self, x: &Var, eps: f32) -> Var {
        self.unary_eps("rsqrt", x, eps)
    }

    /// 1x1 convolution (`[1, C_in, 1, W]` x `[C_out, C_in/groups, 1, 1]`).
    ///
    /// # Errors
    /// Returns an error if ranks or channel divisibility do not match.
    pub fn conv1x1(&mut self, x: &Var, weight: &Var, groups: usize) -> Result<Var, String> {
        self.conv1d_w(x, weight, groups, 0, 0)
    }

    /// 1D convolution along the `W` axis (`[N, C_in, H, W]` x `[C_out, C_in/groups, 1, K]`) with
    /// explicit left/right padding (`pad = [0, 0, pad_left, pad_right]`).
    ///
    /// # Errors
    /// Returns an error if ranks, kernel height, channel divisibility, or output width are invalid.
    pub fn conv1d_w(
        &mut self,
        x: &Var,
        weight: &Var,
        groups: usize,
        pad_left: usize,
        pad_right: usize,
    ) -> Result<Var, String> {
        if x.shape.len() != 4 || weight.shape.len() != 4 {
            return Err("conv1d_w requires rank-4 tensors".into());
        }
        if weight.shape[2] != 1 {
            return Err(format!(
                "conv1d_w requires k_h == 1, got {:?}",
                weight.shape
            ));
        }
        if x.shape[1] != weight.shape[1] * groups || !weight.shape[0].is_multiple_of(groups) {
            return Err(format!(
                "conv1d_w channel mismatch: x={:?} w={:?} g={groups}",
                x.shape, weight.shape
            ));
        }
        let k_w = weight.shape[3];
        let padded_w = x.shape[3]
            .checked_add(pad_left)
            .and_then(|v| v.checked_add(pad_right))
            .ok_or_else(|| "conv1d_w width overflow".to_string())?;
        if padded_w < k_w {
            return Err(format!(
                "conv1d_w kernel width {k_w} exceeds padded input width {padded_w}"
            ));
        }
        let out_w = padded_w - k_w + 1;
        let strides = self.c_i32_vec(&[1, 1]);
        let pad_type = self.c_str(if pad_left == 0 && pad_right == 0 {
            "valid"
        } else {
            "custom"
        });
        let pad = self.c_i32_vec(&[0, 0, pad_left as i32, pad_right as i32]);
        let dilations = self.c_i32_vec(&[1, 1]);
        let grp = self.c_i32(groups as i32);
        let out_shape = vec![x.shape[0], weight.shape[0], x.shape[2], out_w];
        let name = self.fresh("conv");
        self.push_op(
            &name,
            &out_shape,
            "conv",
            &format!(
                "dilations = {dilations}, groups = {grp}, pad = {pad}, pad_type = {pad_type}, \
                 strides = {strides}, weight = {}, x = {}",
                weight.name, x.name
            ),
        );
        Ok(Var {
            name,
            shape: out_shape,
            dtype: Dtype::Fp16,
        })
    }

    /// Split evenly into `num_splits` outputs along `axis`.
    ///
    /// # Errors
    /// Returns an error if the axis size is not divisible by `num_splits`.
    pub fn split_num(
        &mut self,
        x: &Var,
        axis: usize,
        num_splits: usize,
    ) -> Result<Vec<Var>, String> {
        if num_splits == 1 {
            return Ok(vec![x.clone()]);
        }
        if axis >= x.shape.len() || !x.shape[axis].is_multiple_of(num_splits) {
            return Err(format!(
                "split_num invalid: {:?} axis={axis} n={num_splits}",
                x.shape
            ));
        }
        let ax = self.c_i32(axis as i32);
        let ns = self.c_i32(num_splits as i32);
        let mut out_shape = x.shape.clone();
        out_shape[axis] /= num_splits;
        let base = self.fresh("split");
        let names: Vec<String> = (0..num_splits).map(|i| format!("{base}_{i}")).collect();
        let sh_s = fmt_shape(&out_shape);
        let lhs = names
            .iter()
            .map(|n| format!("tensor<fp16, {sh_s}> {n}"))
            .collect::<Vec<_>>()
            .join(", ");
        self.lines.push_str(&format!(
            "    {lhs} = split(axis = {ax}, num_splits = {ns}, x = {})[name = \
             string(\"{base}\")];\n",
            x.name
        ));
        Ok(names
            .into_iter()
            .map(|name| Var {
                name,
                shape: out_shape.clone(),
                dtype: Dtype::Fp16,
            })
            .collect())
    }

    /// Split along `axis` with explicit `split_sizes`.
    ///
    /// # Errors
    /// Returns an error if `split_sizes` does not sum to `x.shape[axis]`.
    pub fn split_sizes(
        &mut self,
        x: &Var,
        axis: usize,
        sizes: &[usize],
    ) -> Result<Vec<Var>, String> {
        if sizes.len() == 1 && sizes[0] == x.shape[axis] {
            return Ok(vec![x.clone()]);
        }
        let sum: usize = sizes.iter().sum();
        if axis >= x.shape.len() || sum != x.shape[axis] {
            return Err(format!(
                "split_sizes invalid: {:?} axis={axis} sizes={sizes:?}",
                x.shape
            ));
        }
        let ax = self.c_i32(axis as i32);
        let sz_i32: Vec<i32> = sizes.iter().map(|&s| s as i32).collect();
        let sv = self.c_i32_vec(&sz_i32);
        let base = self.fresh("split");
        let mut shapes = Vec::with_capacity(sizes.len());
        let mut names = Vec::with_capacity(sizes.len());
        for (i, &s) in sizes.iter().enumerate() {
            let mut sh = x.shape.clone();
            sh[axis] = s;
            shapes.push(sh);
            names.push(format!("{base}_{i}"));
        }
        let lhs = names
            .iter()
            .zip(shapes.iter())
            .map(|(n, sh)| format!("tensor<fp16, {}> {n}", fmt_shape(sh)))
            .collect::<Vec<_>>()
            .join(", ");
        self.lines.push_str(&format!(
            "    {lhs} = split(axis = {ax}, split_sizes = {sv}, x = {})[name = \
             string(\"{base}\")];\n",
            x.name
        ));
        Ok(names
            .into_iter()
            .zip(shapes)
            .map(|(name, shape)| Var {
                name,
                shape,
                dtype: Dtype::Fp16,
            })
            .collect())
    }

    /// Concatenate tensors along `axis`.
    ///
    /// # Errors
    /// Returns an error if input list is empty or non-concat dims disagree.
    pub fn concat(&mut self, values: &[&Var], axis: usize) -> Result<Var, String> {
        if values.is_empty() {
            return Err("concat requires at least one tensor".into());
        }
        if values.len() == 1 {
            return Ok(values[0].clone());
        }
        let mut out_shape = values[0].shape.clone();
        if axis >= out_shape.len() {
            return Err("concat axis out of bounds".into());
        }
        let mut total = out_shape[axis];
        for v in &values[1..] {
            if v.shape.len() != out_shape.len() {
                return Err("concat rank mismatch".into());
            }
            for (d, (&a, &b)) in out_shape.iter().zip(v.shape.iter()).enumerate() {
                if d != axis && a != b {
                    return Err(format!("concat dim {d} mismatch: {a} vs {b}"));
                }
            }
            total += v.shape[axis];
        }
        out_shape[axis] = total;
        let ax = self.c_i32(axis as i32);
        let interleave = self.c_bool(false);
        let names: Vec<&str> = values.iter().map(|v| v.name.as_str()).collect();
        let name = self.fresh("concat");
        let joined = names.join(", ");
        self.push_op(
            &name,
            &out_shape,
            "concat",
            &format!("axis = {ax}, interleave = {interleave}, values = ({joined})"),
        );
        Ok(Var {
            name,
            shape: out_shape,
            dtype: Dtype::Fp16,
        })
    }

    /// Balanced pairwise addition tree (avoids slow `reduce_sum`).
    ///
    /// # Errors
    /// Returns an error if input list is empty or shapes mismatch.
    pub fn sum_tree(&mut self, mut items: Vec<Var>) -> Result<Var, String> {
        if items.is_empty() {
            return Err("sum_tree requires at least one tensor".into());
        }
        while items.len() > 1 {
            let mut next = Vec::with_capacity(items.len().div_ceil(2));
            let mut it = items.into_iter();
            while let Some(a) = it.next() {
                if let Some(b) = it.next() {
                    next.push(self.add(&a, &b)?);
                } else {
                    next.push(a);
                }
            }
            items = next;
        }
        Ok(items.remove(0))
    }

    /// `reduce_max` over `axes`.
    pub fn reduce_max(&mut self, x: &Var, axes: &[i32], keep_dims: bool) -> Var {
        let mut out_shape = Vec::with_capacity(x.shape.len());
        let rank = x.shape.len() as i32;
        for (i, &d) in x.shape.iter().enumerate() {
            let norm_i = i as i32;
            let matched = axes
                .iter()
                .any(|&a| (if a < 0 { a + rank } else { a }) == norm_i);
            if matched {
                if keep_dims {
                    out_shape.push(1);
                }
            } else {
                out_shape.push(d);
            }
        }
        let av = self.c_i32_vec(axes);
        let kd = self.c_bool(keep_dims);
        let name = self.fresh("reduce_max");
        self.push_op(
            &name,
            &out_shape,
            "reduce_max",
            &format!("axes = {av}, keep_dims = {kd}, x = {}", x.name),
        );
        Var {
            name,
            shape: out_shape,
            dtype: Dtype::Fp16,
        }
    }

    /// Finalize this graph as a [`MilTextFunc`] named `func_name`.
    ///
    /// # Errors
    /// Returns an error if `output` is not `[1, C, 1, seq_len]`.
    pub fn finish_text_func(
        mut self,
        func_name: &str,
        output: &Var,
    ) -> Result<MilTextFunc, String> {
        if output.shape.len() != 4
            || output.shape[0] != 1
            || output.shape[2] != 1
            || output.shape[3] != self.seq_len
        {
            return Err(format!(
                "expected output [1, C, 1, {}], got {:?}",
                self.seq_len, output.shape
            ));
        }
        let y_name = format!("{}y", self.prefix);
        let out_sh = fmt_shape(&output.shape);
        let in_sh = fmt_shape(&self.in_shape);
        self.lines.push_str(&format!(
            "    tensor<fp16, {out_sh}> {y_name} = identity(x = {})[name = \
             string(\"{y_name}\")];\n",
            output.name
        ));
        let body = format!(
            "  func {func_name}<ios18>(tensor<fp16, {in_sh}> {}) {{\n{}  }} -> ({y_name});\n",
            self.in_name, self.lines
        );
        Ok(MilTextFunc {
            name: func_name.to_string(),
            in_channels: self.in_shape[1],
            out_channels: output.shape[1],
            seq_len: self.seq_len,
            body,
            blobs: self.blobs,
        })
    }
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::{MilBuilder, merge_mil_text_program};

    #[test]
    fn conv1d_w_emits_custom_and_valid_padding_text() {
        let (mut b, x) = MilBuilder::new_text(64, 32, "p00_");
        let w = b
            .f16_const(&[64, 1, 1, 4], &vec![f16::from_f32(0.25); 64 * 4])
            .expect("weight");
        let y_cust = b.conv1d_w(&x, &w, 64, 3, 0).expect("custom padded conv1d");
        assert_eq!(y_cust.shape, vec![1, 64, 1, 32]);
        let y_val = b
            .conv1d_w(&y_cust, &w, 64, 0, 0)
            .expect("valid padded conv1d");
        assert_eq!(y_val.shape, vec![1, 64, 1, 29]);
        let func = b.finish_text_func("p00", &y_cust).expect("finish");
        let prog = merge_mil_text_program(&[func]).expect("merge");
        assert!(prog.mil_text.contains("\"custom\""));
        assert!(prog.mil_text.contains("\"valid\""));
        assert!(prog.mil_text.contains("[0, 0, 3, 0]"));
    }

    #[test]
    fn conv1d_w_rejects_invalid_kernel_and_channels() {
        let (mut b, x) = MilBuilder::new_text(16, 4, "p00_");
        let bad_kh = b
            .f16_const(&[16, 1, 2, 4], &vec![f16::from_f32(0.0); 16 * 8])
            .expect("bad_kh");
        assert!(b.conv1d_w(&x, &bad_kh, 16, 3, 0).is_err());

        let too_wide = b
            .f16_const(&[16, 1, 1, 8], &vec![f16::from_f32(0.0); 16 * 8])
            .expect("too_wide");
        assert!(b.conv1d_w(&x, &too_wide, 16, 0, 0).is_err());
    }
}
