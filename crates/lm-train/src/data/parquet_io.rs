use std::path::{Path, PathBuf};

use parquet::{
    file::reader::{FileReader, SerializedFileReader},
    record::{Field as ParquetField, Row as ParquetRow},
};
use tokenizers::Tokenizer;

use crate::error::{LmTrainError, Result};

const MAX_DATASET_BYTES: u64 = 256 * 1024 * 1024;

fn parquet_field_to_json(field: &ParquetField) -> serde_json::Value {
    match field {
        ParquetField::Null => serde_json::Value::Null,
        ParquetField::Bool(v) => serde_json::Value::Bool(*v),
        ParquetField::Byte(v) => serde_json::Value::from(*v),
        ParquetField::Short(v) => serde_json::Value::from(*v),
        ParquetField::Int(v) => serde_json::Value::from(*v),
        ParquetField::Long(v) => serde_json::Value::from(*v),
        ParquetField::UByte(v) => serde_json::Value::from(*v),
        ParquetField::UShort(v) => serde_json::Value::from(*v),
        ParquetField::UInt(v) => serde_json::Value::from(*v),
        ParquetField::ULong(v) => serde_json::Value::from(*v),
        ParquetField::Float(v) => serde_json::Number::from_f64(f64::from(*v))
            .map_or(serde_json::Value::Null, serde_json::Value::Number),
        ParquetField::Double(v) => serde_json::Number::from_f64(*v)
            .map_or(serde_json::Value::Null, serde_json::Value::Number),
        ParquetField::Str(s) => serde_json::Value::String(s.clone()),
        ParquetField::Bytes(b) => std::str::from_utf8(b.data())
            .map_or(serde_json::Value::Null, |s| {
                serde_json::Value::String(s.to_owned())
            }),
        ParquetField::Group(row) => parquet_row_to_json(row),
        ParquetField::ListInternal(list) => {
            serde_json::Value::Array(list.elements().iter().map(parquet_field_to_json).collect())
        }
        ParquetField::MapInternal(map) => {
            let mut obj = serde_json::Map::new();
            for (k, v) in map.entries() {
                if let ParquetField::Str(key) = k {
                    obj.insert(key.clone(), parquet_field_to_json(v));
                }
            }
            serde_json::Value::Object(obj)
        }
        _ => serde_json::Value::Null,
    }
}

pub(super) fn parquet_row_to_json(row: &ParquetRow) -> serde_json::Value {
    let mut obj = serde_json::Map::new();
    for (name, field) in row.get_column_iter() {
        if !matches!(field, ParquetField::Null) {
            obj.insert(name.clone(), parquet_field_to_json(field));
        }
    }
    serde_json::Value::Object(obj)
}

#[allow(clippy::disallowed_methods)]
pub(super) fn collect_parquet_shards(path: &Path) -> Result<Vec<PathBuf>> {
    let meta = std::fs::metadata(path)?;
    if meta.is_file() {
        let is_pq = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("parquet"));
        return Ok(if is_pq {
            vec![path.to_path_buf()]
        } else {
            Vec::new()
        });
    }
    if meta.is_dir() {
        let mut shards: Vec<PathBuf> = std::fs::read_dir(path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("parquet"))
            })
            .collect();
        shards.sort();
        return Ok(shards);
    }
    Ok(Vec::new())
}

/// Counts total rows across a `.parquet` file or directory of `.parquet` shards by reading only
/// Parquet file footers (`O(1)` per shard, zero row decompression).
///
/// Returns `Ok(None)` when `path` is not a Parquet file or directory containing `.parquet` shards.
///
/// # Errors
///
/// Returns [`LmTrainError`] if a Parquet shard cannot be opened or its footer is corrupt.
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn count_parquet_rows(path: &Path) -> Result<Option<usize>> {
    let shards = collect_parquet_shards(path)?;
    if shards.is_empty() {
        return Ok(None);
    }
    let mut total = 0_usize;
    for shard in shards {
        let file = std::fs::File::open(&shard)?;
        let reader = SerializedFileReader::new(file).map_err(|e| {
            LmTrainError::InvalidInput(format!("parquet `{}` footer error: {e}", shard.display()))
        })?;
        let rows = usize::try_from(reader.metadata().file_metadata().num_rows()).map_err(|_| {
            LmTrainError::InvalidInput(format!("parquet `{}` row count overflow", shard.display()))
        })?;
        total = total.saturating_add(rows);
    }
    Ok(Some(total))
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub(super) fn for_each_parquet_row_json<F>(path: &Path, mut f: F) -> Result<()>
where
    F: FnMut(usize, serde_json::Value) -> Result<()>,
{
    let shards = collect_parquet_shards(path)?;
    if shards.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "no .parquet files found at `{}`",
            path.display()
        )));
    }
    let mut row_idx = 0_usize;
    for shard in shards {
        let file = std::fs::File::open(&shard)?;
        let reader = SerializedFileReader::new(file).map_err(|e| {
            LmTrainError::InvalidInput(format!("parquet `{}` open error: {e}", shard.display()))
        })?;
        let iter = reader.get_row_iter(None).map_err(|e| {
            LmTrainError::InvalidInput(format!("parquet `{}` row iter error: {e}", shard.display()))
        })?;
        for row_res in iter {
            let row = row_res.map_err(|e| {
                LmTrainError::InvalidInput(format!(
                    "parquet `{}` row {} decode error: {e}",
                    shard.display(),
                    row_idx + 1
                ))
            })?;
            f(row_idx, parquet_row_to_json(&row))?;
            row_idx += 1;
        }
    }
    Ok(())
}

/// Minimal RFC-4180 CSV/TSV parser supporting quoted fields, escaped quotes `""`, and embedded
/// newlines without adding external crate dependencies.
pub(super) fn parse_delimited_table(input: &str, delim: char) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut cur_row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else if ch == '"' && field.is_empty() {
            in_quotes = true;
        } else if ch == delim {
            cur_row.push(std::mem::take(&mut field));
        } else if ch == '\n' {
            if field.ends_with('\r') {
                field.pop();
            }
            cur_row.push(std::mem::take(&mut field));
            if cur_row.iter().any(|c| !c.trim().is_empty()) {
                rows.push(std::mem::take(&mut cur_row));
            } else {
                cur_row.clear();
            }
        } else {
            field.push(ch);
        }
    }
    if field.ends_with('\r') {
        field.pop();
    }
    if !field.is_empty() || !cur_row.is_empty() {
        cur_row.push(field);
        if cur_row.iter().any(|c| !c.trim().is_empty()) {
            rows.push(cur_row);
        }
    }
    rows
}

#[allow(clippy::disallowed_methods)]
pub(super) fn read_bounded_jsonl(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() {
        return Err(LmTrainError::InvalidInput(format!(
            "`{}` is not a regular file",
            path.display()
        )));
    }
    if meta.len() > MAX_DATASET_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "`{}` exceeds max dataset size ({MAX_DATASET_BYTES} bytes)",
            path.display()
        )));
    }
    Ok(std::fs::read_to_string(path)?)
}

pub(super) fn encode_text(
    tokenizer: &Tokenizer,
    text: &str,
    add_special: bool,
) -> Result<Vec<u32>> {
    let enc = tokenizer
        .encode(text, add_special)
        .map_err(|e| LmTrainError::Tokenizer(e.to_string()))?;
    Ok(enc.get_ids().to_vec())
}

/// Renders a single chat turn in ChatML format (`<|im_start|>role\ncontent<|im_end|>\n`).
pub(super) fn format_chat_turn(role: &str, content: &str, close: bool) -> String {
    if close {
        format!("<|im_start|>{role}\n{content}<|im_end|>\n")
    } else {
        format!("<|im_start|>{role}\n{content}")
    }
}
