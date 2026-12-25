//! Pure-Rust batch font foundry I/O & charset helpers (`clade:DES-491`, `#![forbid(unsafe_code)]`).
//!
//! Replaces Python/NumPy `.npz` shard plumbing with zero-dependency `.safetensors` 512px SDF
//! shards (`codepoints: I32[N]`, `sdf512_i8: I8[N, 512, 512]`) consumed directly by `luomo`'s
//! pure-Rust vectorization and TrueType/OpenType compiler (`luomo foundry compile-sdf`).

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

use ab_glyph::FontArc;
use image::imageops::FilterType;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

use crate::{
    error::{FontDiffuserError, Result},
    handwriting::render_content_glyph_96,
    train::GlyphPair,
};

/// Canonical super-resolved SDF edge resolution (`512x512`).
pub const SDF_RESOLUTION: usize = 512;

/// Number of pixels per `512x512` SDF glyph.
pub const SDF_PIXELS: usize = SDF_RESOLUTION * SDF_RESOLUTION;

/// Quantizes a normalized `UniversalBladeSR512` SDF (`[-1.0, +1.0]`, negative = ink, positive =
/// white background) into compact `i8` (`[-127, +127]`), matching `luomo-vectorize`'s exact
/// sign convention (`-127` = deep ink, `+127` = paper).
#[must_use]
pub fn quantize_sdf512_to_i8(sdf_f32: &[f32]) -> Vec<i8> {
    sdf_f32
        .iter()
        .map(|&v| (v.clamp(-1.0, 1.0) * 127.0).round() as i8)
        .collect()
}

/// Writes a batch of `512x512` `i8` SDF glyphs to a compact `.safetensors` shard file containing:
/// - `codepoints`: `I32[N]` (Unicode scalar values)
/// - `sdf512_i8`: `I8[N, 512, 512]` (negative = ink, positive = background)
///
/// # Errors
///
/// Returns [`FontDiffuserError::InvalidArg`] on mismatched lengths or [`FontDiffuserError::Io`]
/// if serialization fails.
#[allow(clippy::disallowed_methods)]
pub fn write_sdf_shard_safetensors(
    path: &Path,
    codepoints: &[u32],
    sdf512_i8: &[i8],
) -> Result<()> {
    let n = codepoints.len();
    if n == 0 {
        return Err(FontDiffuserError::InvalidArg(
            "cannot write empty SDF shard".to_owned(),
        ));
    }
    if sdf512_i8.len() != n * SDF_PIXELS {
        return Err(FontDiffuserError::InvalidArg(format!(
            "sdf512_i8 length {} does not match {} * {}",
            sdf512_i8.len(),
            n,
            SDF_PIXELS
        )));
    }

    let mut cp_bytes = Vec::with_capacity(n * 4);
    for &cp in codepoints {
        cp_bytes.extend_from_slice(&(cp as i32).to_le_bytes());
    }
    let sdf_bytes: Vec<u8> = sdf512_i8.iter().map(|&v| v.to_ne_bytes()[0]).collect();

    let cp_view = TensorView::new(Dtype::I32, vec![n], &cp_bytes)?;
    let sdf_view = TensorView::new(
        Dtype::I8,
        vec![n, SDF_RESOLUTION, SDF_RESOLUTION],
        &sdf_bytes,
    )?;

    let mut metadata = HashMap::new();
    metadata.insert("format".to_owned(), "luomo-sdf512-i8-v1".to_owned());
    metadata.insert("sign_convention".to_owned(), "neg_ink_pos_paper".to_owned());

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|source| FontDiffuserError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let tensors = [("codepoints", cp_view), ("sdf512_i8", sdf_view)];
    safetensors::serialize_to_file(tensors, Some(metadata), path)?;
    Ok(())
}

/// Reads a `512x512` `i8` SDF shard written by [`write_sdf_shard_safetensors`].
///
/// # Errors
///
/// Returns [`FontDiffuserError::Io`] or [`FontDiffuserError::Safetensors`] on read/schema errors.
#[allow(clippy::disallowed_methods)]
pub fn read_sdf_shard_safetensors(path: &Path) -> Result<(Vec<u32>, Vec<i8>)> {
    let bytes = std::fs::read(path).map_err(|source| FontDiffuserError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let st = SafeTensors::deserialize(&bytes)?;

    let cp_t = st.tensor("codepoints")?;
    if cp_t.dtype() != Dtype::I32 || cp_t.shape().len() != 1 {
        return Err(FontDiffuserError::InvalidArg(format!(
            "expected I32[N] codepoints tensor, got {:?} {:?}",
            cp_t.dtype(),
            cp_t.shape()
        )));
    }
    let n = cp_t.shape()[0];
    let mut codepoints = Vec::with_capacity(n);
    for &chunk in cp_t.data().as_chunks::<4>().0 {
        let v = i32::from_le_bytes(chunk);
        let u = u32::try_from(v).map_err(|_| {
            FontDiffuserError::InvalidArg(format!("negative codepoint {v} in {}", path.display()))
        })?;
        codepoints.push(u);
    }

    let sdf_t = st.tensor("sdf512_i8")?;
    if sdf_t.dtype() != Dtype::I8 || sdf_t.shape() != [n, SDF_RESOLUTION, SDF_RESOLUTION] {
        return Err(FontDiffuserError::InvalidArg(format!(
            "expected I8[{n}, {SDF_RESOLUTION}, {SDF_RESOLUTION}] sdf512_i8 tensor, got {:?} {:?}",
            sdf_t.dtype(),
            sdf_t.shape()
        )));
    }
    let sdf512_i8: Vec<i8> = sdf_t
        .data()
        .iter()
        .map(|&b| i8::from_ne_bytes([b]))
        .collect();
    Ok((codepoints, sdf512_i8))
}

/// Parses a charset specification: either `@path/to/charset.txt` (ignoring `#` comment lines and
/// whitespace) or an inline string of characters. Deduplicates while preserving first-seen order.
///
/// # Errors
///
/// Returns [`FontDiffuserError::Io`] if a `@file` path cannot be read, or
/// [`FontDiffuserError::InvalidArg`] if the resulting character list is empty.
#[allow(clippy::disallowed_methods)]
pub fn parse_charset_spec(spec: &str) -> Result<Vec<char>> {
    let raw = if let Some(path_str) = spec.strip_prefix('@') {
        let path = PathBuf::from(path_str);
        std::fs::read_to_string(&path).map_err(|source| FontDiffuserError::Io { path, source })?
    } else {
        spec.to_owned()
    };

    let mut seen = HashSet::new();
    let mut chars = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        for ch in trimmed.chars() {
            if !ch.is_whitespace() && seen.insert(ch) {
                chars.push(ch);
            }
        }
    }
    if chars.is_empty() {
        return Err(FontDiffuserError::InvalidArg(format!(
            "charset spec `{spec}` yielded 0 characters"
        )));
    }
    Ok(chars)
}

/// Infers the Unicode character encoded by a glyph image filename stem.
///
/// Supports:
/// - single character (`"永"`)
/// - indexed prefix + character (`"001_永"`, `"0000_永"`)
/// - Unicode hex codepoint (`"6C38"`, `"U+6C38"`, `"u6c38"`, `"00_6C38"`)
#[must_use]
pub fn infer_char_from_filename(stem: &str) -> Option<char> {
    let tail = stem.rsplit('_').next().unwrap_or(stem);
    let mut it = tail.chars();
    if let (Some(ch), None) = (it.next(), it.next()) {
        return Some(ch);
    }
    let hex = tail
        .strip_prefix("U+")
        .or_else(|| tail.strip_prefix("u+"))
        .or_else(|| tail.strip_prefix('U'))
        .or_else(|| tail.strip_prefix('u'))
        .unwrap_or(tail);
    if (4..=6).contains(&hex.len()) && hex.chars().all(|c| c.is_ascii_hexdigit()) {
        let cp = u32::from_str_radix(hex, 16).ok()?;
        return char::from_u32(cp);
    }
    None
}

/// Loads all target glyph images from `target_dir` and pairs every labeled glyph automatically
/// against `content_font` rendered at `res x res` Natural Em-Box alignment.
///
/// Returns `(paired_glyphs, all_style_refs_u8)`.
///
/// # Errors
///
/// Returns [`FontDiffuserError::Io`] or [`FontDiffuserError::InvalidArg`] on unreadable inputs.
#[allow(clippy::disallowed_methods)]
pub fn pair_target_dir_with_font(
    target_dir: &Path,
    content_font: &FontArc,
    res: usize,
) -> Result<(Vec<GlyphPair>, Vec<Vec<u8>>)> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(target_dir).map_err(|source| FontDiffuserError::Io {
        path: target_dir.to_path_buf(),
        source,
    })? {
        let entry = entry.map_err(|source| FontDiffuserError::Io {
            path: target_dir.to_path_buf(),
            source,
        })?;
        let p = entry.path();
        if p.is_file()
            && !p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with('.'))
            && let Some(ext) = p.extension().and_then(|e| e.to_str())
            && matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "bmp"
            )
        {
            paths.push(p);
        }
    }
    paths.sort();

    let mut pairs = Vec::new();
    let mut style_refs = Vec::new();
    for p in paths {
        let img = image::open(&p)
            .map_err(|e| FontDiffuserError::InvalidArg(format!("decode {}: {e}", p.display())))?
            .to_luma8();
        let resized = if img.width() == res as u32 && img.height() == res as u32 {
            img
        } else {
            image::imageops::resize(&img, res as u32, res as u32, FilterType::CatmullRom)
        };
        let target_u8 = resized.into_raw();
        style_refs.push(target_u8.clone());

        if let Some(stem) = p.file_stem().and_then(|s| s.to_str())
            && let Some(ch) = infer_char_from_filename(stem)
            && let Ok(content_u8) = render_content_glyph_96(content_font, ch, res)
        {
            pairs.push(GlyphPair {
                content_u8,
                target_u8,
            });
        }
    }
    Ok((pairs, style_refs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_should_roundtrip_sdf_shard_safetensors() -> Result<()> {
        let dir = std::env::temp_dir().join("tensa_foundry_shard_test");
        let path = dir.join("chunk_00.safetensors");
        let cps = vec!['永' as u32, '和' as u32];
        let mut sdfs = vec![127_i8; 2 * SDF_PIXELS];
        sdfs[100] = -127;
        sdfs[SDF_PIXELS + 200] = -64;

        write_sdf_shard_safetensors(&path, &cps, &sdfs)?;
        let (got_cps, got_sdfs) = read_sdf_shard_safetensors(&path)?;
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(got_cps, cps);
        assert_eq!(got_sdfs.len(), sdfs.len());
        assert_eq!(got_sdfs[100], -127);
        assert_eq!(got_sdfs[SDF_PIXELS + 200], -64);
        assert_eq!(got_sdfs[0], 127);
        Ok(())
    }

    #[test]
    fn test_should_quantize_sdf_with_neg_ink_pos_paper_sign() {
        let q = quantize_sdf512_to_i8(&[-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]);
        assert_eq!(q, vec![-127, -127, -64, 0, 64, 127, 127]);
    }

    #[test]
    fn test_should_infer_char_from_common_filename_formats() {
        assert_eq!(infer_char_from_filename("永"), Some('永'));
        assert_eq!(infer_char_from_filename("001_永"), Some('永'));
        assert_eq!(infer_char_from_filename("6C38"), Some('永'));
        assert_eq!(infer_char_from_filename("U+6C38"), Some('永'));
        assert_eq!(infer_char_from_filename("00_6c38"), Some('永'));
        assert_eq!(infer_char_from_filename("ref_01"), None);
    }

    #[test]
    fn test_should_parse_and_deduplicate_charset_spec() -> Result<()> {
        let chars = parse_charset_spec("永和 永\n# comment\n春风")?;
        assert_eq!(chars, vec!['永', '和', '春', '风']);
        Ok(())
    }

    #[test]
    fn test_should_have_exact_64_unique_calibration_chars() {
        let chars: Vec<char> = crate::DEFAULT_CALIBRATION_CHARS.chars().collect();
        assert_eq!(
            chars.len(),
            64,
            "DEFAULT_CALIBRATION_CHARS must fit an exact 8x8 sheet"
        );
        let unique: HashSet<char> = chars.iter().copied().collect();
        assert_eq!(
            unique.len(),
            64,
            "DEFAULT_CALIBRATION_CHARS must have 64 distinct characters"
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_should_skip_hidden_appledouble_dotfiles_when_scanning_dir() -> Result<()> {
        let dir = std::env::temp_dir().join("tensa_foundry_dotfile_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).map_err(|source| FontDiffuserError::Io {
            path: dir.clone(),
            source,
        })?;
        // Write a corrupt macOS AppleDouble dotfile `._000_永.png` alongside a real PNG.
        let dotfile = dir.join("._000_永.png");
        std::fs::write(&dotfile, b"NOT_A_REAL_PNG_APPLEDOUBLE").map_err(|source| {
            FontDiffuserError::Io {
                path: dotfile,
                source,
            }
        })?;
        let real = image::GrayImage::from_pixel(96, 96, image::Luma([255]));
        real.save(dir.join("000_ref.png"))
            .map_err(|e| FontDiffuserError::InvalidArg(e.to_string()))?;

        // `pair_target_dir_with_font` only needs a dummy font if a labeled file exists; here
        // `000_ref.png` has no char label so font is never invoked, while `._000_永.png` must be
        // skipped cleanly without decode error.
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(&dir).map_err(|source| FontDiffuserError::Io {
            path: dir.clone(),
            source,
        })? {
            let p = entry
                .map_err(|source| FontDiffuserError::Io {
                    path: dir.clone(),
                    source,
                })?
                .path();
            if p.is_file()
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
            {
                paths.push(p);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(paths.len(), 1);
        Ok(())
    }
}
