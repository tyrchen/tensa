//! Pure-Rust single-page handwriting photo digitization & personalization pipeline
//! (`clade:DES-491` Phase 4, `#![forbid(unsafe_code)]`, zero OpenCV / zero Python).
//!
//! Supports BOTH:
//! 1. **Guided Calibration Sheets** ([`generate_calibration_sheet`]): printable A4 sheet with 4
//!    black corner fiducials + light-cyan drop-out grid (`64` balanced Hanzi covering all 32 stroke
//!    primitives and radical layouts).
//! 2. **Freeform Notebook / Letter Photos**: illumination-invariant shadow removal + Otsu adaptive
//!    ink extraction + connected-component stroke clustering + reading-order sorting.

use std::path::Path;

use ab_glyph::{Font, FontArc, PxScale, ScaleFont, point};
use image::{GrayImage, Luma, Rgb, RgbImage, imageops::FilterType};

use crate::error::{FontDiffuserError, Result};

/// Curated 64-character handwriting calibration set covering all 32 basic strokes, radical
/// topologies (left-right, top-bottom, enclosure, single-body), and stroke densities.
pub const DEFAULT_CALIBRATION_CHARS: &str =
    "永和春风山水明月云龙墨书画天地人一二三四五六七八九十口日心手木火土金花草竹林松柏梅兰青红白黑国回问同飞鸟鹤听声光色电网络信息标准";

/// Canonical rectified canvas dimensions (`width x height`) used by [`generate_calibration_sheet`]
/// and fiducial perspective rectification.
pub const SHEET_WIDTH: u32 = 1600;
/// Canonical rectified canvas height.
pub const SHEET_HEIGHT: u32 = 2000;
/// Corner fiducial square center inset from canvas edge (pixels).
const FIDUCIAL_INSET: f64 = 72.0;
/// Corner fiducial square side length (pixels).
const FIDUCIAL_SIZE: u32 = 44;
/// Grid layout top offset (pixels) on the canonical sheet.
const GRID_TOP: u32 = 165;
/// Grid layout horizontal margin (pixels) on the canonical sheet.
const GRID_MARGIN_X: u32 = 128;
/// Grid layout bottom margin (pixels) on the canonical sheet.
const GRID_MARGIN_BOTTOM: u32 = 125;

/// Loads an OpenType/TrueType font file (`.ttf` / `.otf`) for pure-Rust content glyph rendering.
///
/// # Errors
///
/// Returns [`FontDiffuserError::Io`] or [`FontDiffuserError::InvalidArg`] if the file cannot be
/// read or parsed.
#[allow(clippy::disallowed_methods)]
pub fn load_content_font(path: &Path) -> Result<FontArc> {
    let bytes = std::fs::read(path).map_err(|source| FontDiffuserError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    FontArc::try_from_vec(bytes)
        .map_err(|e| FontDiffuserError::InvalidArg(format!("invalid font {}: {e}", path.display())))
}

/// Renders a single character `ch` in Natural Em-Box alignment onto a `size x size` grayscale
/// canvas (black ink `0` on pure white `255`), matching FontDiffuser's content encoder format.
///
/// # Errors
///
/// Returns [`FontDiffuserError::InvalidArg`] if `size == 0` or the glyph is missing from `font`.
pub fn render_content_glyph_96(font: &FontArc, ch: char, size: usize) -> Result<Vec<u8>> {
    if size == 0 {
        return Err(FontDiffuserError::InvalidArg("size must be > 0".to_owned()));
    }
    let glyph_id = font.glyph_id(ch);
    if glyph_id.0 == 0 && ch != ' ' {
        return Err(FontDiffuserError::InvalidArg(format!(
            "character `{ch}` (U+{:04X}) missing from content font",
            ch as u32
        )));
    }
    // `ab_glyph::PxScale` scales `(ascent - descent)` rather than `units_per_em`. Multiply by
    // `(ascent - descent) / units_per_em` so `em_px = size * 0.78` matches FreeType/PIL Natural
    // Em-Box sizing across all CJK `.ttf`/`.otf` fonts.
    let upm = font.units_per_em().unwrap_or(1000.0).max(1.0);
    let line_h = (font.ascent_unscaled() - font.descent_unscaled()).max(upm);
    let em_px = (size as f32) * 0.78;
    let scale = PxScale::from(em_px * (line_h / upm));
    let scaled = font.as_scaled(scale);
    let glyph = glyph_id.with_scale_and_position(scale, point(0.0, 0.0));

    let mut canvas = vec![255_u8; size * size];
    if let Some(outlined) = font.outline_glyph(glyph) {
        let bb = outlined.px_bounds();
        let gw = bb.width();
        let gh = bb.height();
        let ox = ((size as f32) - gw) * 0.5 - bb.min.x;
        // Preserve natural em-box vertical balance while gently keeping tall/flat glyphs centered.
        let natural_baseline = (size as f32) * 0.11 + scaled.ascent();
        let center_oy = ((size as f32) - gh) * 0.5 - bb.min.y;
        let oy = if gh < (size as f32) * 0.35 {
            center_oy
        } else {
            0.35 * natural_baseline + 0.65 * center_oy
        };

        outlined.draw(|gx, gy, cov| {
            let x = (gx as f32 + bb.min.x + ox).round() as i32;
            let y = (gy as f32 + bb.min.y + oy).round() as i32;
            if x >= 0 && x < size as i32 && y >= 0 && y < size as i32 {
                let idx = (y as usize) * size + (x as usize);
                let ink = (255.0 * (1.0 - cov.clamp(0.0, 1.0))).round() as u8;
                canvas[idx] = canvas[idx].min(ink);
            }
        });
    }
    Ok(canvas)
}

/// Generates a printable A4-proportioned handwriting calibration sheet PNG (`1600 x 2000`) with:
/// - 4 black corner fiducial squares for automatic smartphone perspective rectification
/// - Light-cyan drop-out grid boxes (`cols x rows`) + subtle crosshairs + corner reference prompts
///   that are automatically stripped during ink extraction.
#[must_use]
pub fn generate_calibration_sheet(
    content_font: Option<&FontArc>,
    chars: &[char],
    cols: usize,
) -> RgbImage {
    let cols = cols.max(1);
    let rows = chars.len().div_ceil(cols).max(1);
    let mut img = RgbImage::from_pixel(SHEET_WIDTH, SHEET_HEIGHT, Rgb([255, 255, 255]));

    // 1. Draw 4 solid black corner fiducials
    let half = FIDUCIAL_SIZE / 2;
    let centers = [
        (FIDUCIAL_INSET as u32, FIDUCIAL_INSET as u32),
        (SHEET_WIDTH - FIDUCIAL_INSET as u32, FIDUCIAL_INSET as u32),
        (
            SHEET_WIDTH - FIDUCIAL_INSET as u32,
            SHEET_HEIGHT - FIDUCIAL_INSET as u32,
        ),
        (FIDUCIAL_INSET as u32, SHEET_HEIGHT - FIDUCIAL_INSET as u32),
    ];
    for (cx, cy) in centers {
        for y in cy.saturating_sub(half)..(cy + half).min(SHEET_HEIGHT) {
            for x in cx.saturating_sub(half)..(cx + half).min(SHEET_WIDTH) {
                img.put_pixel(x, y, Rgb([12, 12, 12]));
            }
        }
    }

    // 2. Draw light-cyan drop-out grid (`B - R >= 55` -> vanishes cleanly during ink scan!)
    let grid_w = SHEET_WIDTH - 2 * GRID_MARGIN_X;
    let grid_h = SHEET_HEIGHT - GRID_TOP - GRID_MARGIN_BOTTOM;
    let cell = (grid_w / cols as u32).min(grid_h / rows as u32);
    let total_w = cell * cols as u32;
    let total_h = cell * rows as u32;
    let x0 = (SHEET_WIDTH - total_w) / 2;
    let y0 = GRID_TOP + (grid_h - total_h) / 2;

    let border_col = Rgb([170, 215, 245]);
    let cross_col = Rgb([208, 234, 250]);
    let prompt_col = Rgb([155, 205, 242]);

    for r in 0..rows as u32 {
        for c in 0..cols as u32 {
            let bx = x0 + c * cell;
            let by = y0 + r * cell;
            let pad = 6_u32;
            let lx = bx + pad;
            let ty = by + pad;
            let rx = bx + cell - pad;
            let bot = by + cell - pad;
            // Outer cell box (2px)
            for t in 0..2 {
                for x in lx..=rx {
                    img.put_pixel(x, ty + t, border_col);
                    img.put_pixel(x, bot - t, border_col);
                }
                for y in ty..=bot {
                    img.put_pixel(lx + t, y, border_col);
                    img.put_pixel(rx - t, y, border_col);
                }
            }
            // Dashed center crosshairs
            let mx = (lx + rx) / 2;
            let my = (ty + bot) / 2;
            for x in (lx + 6..rx - 6).step_by(6) {
                for dx in 0..3 {
                    if x + dx < rx {
                        img.put_pixel(x + dx, my, cross_col);
                    }
                }
            }
            for y in (ty + 6..bot - 6).step_by(6) {
                for dy in 0..3 {
                    if y + dy < bot {
                        img.put_pixel(mx, y + dy, cross_col);
                    }
                }
            }

            // Tiny light-cyan reference glyph in top-left corner of cell
            let idx = (r as usize) * cols + (c as usize);
            if let (Some(&ch), Some(font)) = (chars.get(idx), content_font)
                && let Ok(mini) = render_content_glyph_96(font, ch, 26)
            {
                for py in 0..26_u32 {
                    for px in 0..26_u32 {
                        let v = mini[(py * 26 + px) as usize];
                        if v < 210 {
                            let alpha = f32::from(255 - v) / 255.0;
                            let dx = lx + 4 + px;
                            let dy = ty + 4 + py;
                            if dx < rx && dy < bot {
                                let bg = img.get_pixel(dx, dy).0;
                                let blend = |b: u8, f: u8| -> u8 {
                                    (f32::from(b) * (1.0 - alpha) + f32::from(f) * alpha).round()
                                        as u8
                                };
                                img.put_pixel(
                                    dx,
                                    dy,
                                    Rgb([
                                        blend(bg[0], prompt_col.0[0]),
                                        blend(bg[1], prompt_col.0[1]),
                                        blend(bg[2], prompt_col.0[2]),
                                    ]),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    img
}

/// Options controlling [`scan_handwriting_page`].
#[derive(Debug, Clone)]
pub struct ScanOptions {
    /// Expected number of template columns when scanning a guided calibration sheet (default `8`).
    pub grid_cols: Option<usize>,
    /// Expected number of template rows (derived from `labels.len()` when omitted).
    pub grid_rows: Option<usize>,
    /// Optional reading-order transcript labeling each extracted glyph (e.g.
    /// `DEFAULT_CALIBRATION_CHARS` or user's paragraph text).
    pub labels: Vec<char>,
    /// Disable automatic 4-corner fiducial rectification even if dark corner squares exist.
    pub no_rectify: bool,
    /// Target normalized glyph size (default `96`).
    pub glyph_size: usize,
    /// Suppress light-cyan / faint-red printed guide lines before ink extraction (default `true`).
    pub drop_colored_grid: bool,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            grid_cols: None,
            grid_rows: None,
            labels: Vec::new(),
            no_rectify: false,
            glyph_size: 96,
            drop_colored_grid: true,
        }
    }
}

/// Axis-aligned bounding box in rectified page pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelBox {
    /// Left X coordinate (inclusive).
    pub x0: u32,
    /// Top Y coordinate (inclusive).
    pub y0: u32,
    /// Right X coordinate (exclusive).
    pub x1: u32,
    /// Bottom Y coordinate (exclusive).
    pub y1: u32,
}

/// One segmented, illumination-normalized handwriting glyph ready for LoRA training / style bank.
#[derive(Debug, Clone)]
pub struct ExtractedGlyph {
    /// 0-based reading-order index.
    pub index: usize,
    /// Optional Unicode character label from template/transcript.
    pub ch: Option<char>,
    /// Normalized `glyph_size x glyph_size` grayscale `u8` (black ink on pure white `255`).
    pub img_96: Vec<u8>,
    /// Bounding box in the processed page image.
    pub bbox: PixelBox,
    /// Fraction of dark ink pixels (`< 160`) in the normalized `96x96` glyph.
    pub ink_ratio: f32,
}

/// Full output of [`scan_handwriting_page`].
#[derive(Debug)]
pub struct ScannedHandwritingPage {
    /// Whether 4-corner fiducial perspective rectification was applied.
    pub rectified: bool,
    /// Whether template-grid slicing (`true`) or freeform connected-component clustering (`false`)
    /// was used.
    pub used_template_grid: bool,
    /// Extracted normalized glyphs in reading order.
    pub glyphs: Vec<ExtractedGlyph>,
    /// Annotated preview image showing detected glyph boxes (green) on the cleaned page.
    pub annotated_preview: RgbImage,
    /// Contact sheet grid displaying all extracted `96x96` glyphs.
    pub contact_sheet: RgbImage,
}

/// Digitizes a single photograph or scan of handwritten Chinese characters into clean, centered
/// `96x96` grayscale glyphs ready for `FontDiffuserLoraTrainer` and `FontDiffuserPipeline`.
///
/// # Errors
///
/// Returns [`FontDiffuserError::InvalidArg`] if the image is empty or `glyph_size == 0`.
pub fn scan_handwriting_page(
    photo: &RgbImage,
    opts: &ScanOptions,
) -> Result<ScannedHandwritingPage> {
    let (pw, ph) = photo.dimensions();
    if pw < 32 || ph < 32 || opts.glyph_size == 0 {
        return Err(FontDiffuserError::InvalidArg(format!(
            "invalid photo dimensions ({pw}x{ph}) or glyph_size={}",
            opts.glyph_size
        )));
    }

    // 1. Optional 4-corner fiducial perspective rectification
    let (work_img, rectified) = if !opts.no_rectify
        && let Some(corners) = detect_four_corner_fiducials(photo)
    {
        let dst = [
            (FIDUCIAL_INSET, FIDUCIAL_INSET),
            (f64::from(SHEET_WIDTH) - FIDUCIAL_INSET, FIDUCIAL_INSET),
            (
                f64::from(SHEET_WIDTH) - FIDUCIAL_INSET,
                f64::from(SHEET_HEIGHT) - FIDUCIAL_INSET,
            ),
            (f64::from(SHEET_HEIGHT) - FIDUCIAL_INSET, FIDUCIAL_INSET),
        ];
        // Note: corner 3 is bottom-left `(FIDUCIAL_INSET, SHEET_HEIGHT - FIDUCIAL_INSET)`.
        let dst_pts = [
            dst[0],
            dst[1],
            dst[2],
            (FIDUCIAL_INSET, f64::from(SHEET_HEIGHT) - FIDUCIAL_INSET),
        ];
        if let Some(h_inv) = solve_homography(&dst_pts, &corners) {
            (
                warp_perspective_rgb(photo, &h_inv, SHEET_WIDTH, SHEET_HEIGHT),
                true,
            )
        } else {
            (photo.clone(), false)
        }
    } else {
        (photo.clone(), false)
    };

    // 2. Illumination-invariant shadow removal + colored grid-line drop-out -> clean grayscale ink
    let clean_gray = extract_clean_ink_page(&work_img, opts.drop_colored_grid);
    let (w, h) = clean_gray.dimensions();

    // 3. Segment glyphs via either Template Grid mode or Freeform Connected-Component mode
    let use_template = rectified || opts.grid_cols.is_some();
    let mut glyphs = Vec::new();
    let mut boxes = Vec::new();

    if use_template {
        let cols = opts.grid_cols.unwrap_or(8).max(1);
        let rows = opts
            .grid_rows
            .unwrap_or_else(|| {
                if opts.labels.is_empty() {
                    8
                } else {
                    opts.labels.len().div_ceil(cols)
                }
            })
            .max(1);
        let (x0, y0, cell) = if rectified {
            let grid_w = SHEET_WIDTH - 2 * GRID_MARGIN_X;
            let grid_h = SHEET_HEIGHT - GRID_TOP - GRID_MARGIN_BOTTOM;
            let c_sz = (grid_w / cols as u32).min(grid_h / rows as u32);
            let gx0 = (SHEET_WIDTH - c_sz * cols as u32) / 2;
            let gy0 = GRID_TOP + (grid_h - c_sz * rows as u32) / 2;
            (gx0, gy0, c_sz)
        } else {
            let c_sz = (w / cols as u32).min(h / rows as u32);
            let gx0 = (w - c_sz * cols as u32) / 2;
            let gy0 = (h - c_sz * rows as u32) / 2;
            (gx0, gy0, c_sz)
        };

        let inset = ((cell as f32) * 0.08).round() as u32;
        for r in 0..rows as u32 {
            for c in 0..cols as u32 {
                let idx = (r as usize) * cols + (c as usize);
                if !opts.labels.is_empty() && idx >= opts.labels.len() {
                    break;
                }
                let bx0 = (x0 + c * cell + inset).min(w.saturating_sub(1));
                let by0 = (y0 + r * cell + inset).min(h.saturating_sub(1));
                let bx1 = (x0 + (c + 1) * cell).saturating_sub(inset).min(w);
                let by1 = (y0 + (r + 1) * cell).saturating_sub(inset).min(h);
                if bx1 <= bx0 + 4 || by1 <= by0 + 4 {
                    continue;
                }
                let cell_box = PixelBox {
                    x0: bx0,
                    y0: by0,
                    x1: bx1,
                    y1: by1,
                };
                if let Some((img_96, tight_box, ink_ratio)) =
                    normalize_glyph_crop(&clean_gray, cell_box, opts.glyph_size)
                {
                    boxes.push(tight_box);
                    glyphs.push(ExtractedGlyph {
                        index: glyphs.len(),
                        ch: opts.labels.get(idx).copied(),
                        img_96,
                        bbox: tight_box,
                        ink_ratio,
                    });
                }
            }
        }
    } else {
        let cluster_boxes = segment_freeform_glyphs(&clean_gray);
        for (i, bbox) in cluster_boxes.into_iter().enumerate() {
            if let Some((img_96, tight_box, ink_ratio)) =
                normalize_glyph_crop(&clean_gray, bbox, opts.glyph_size)
            {
                boxes.push(tight_box);
                glyphs.push(ExtractedGlyph {
                    index: glyphs.len(),
                    ch: opts.labels.get(i).copied(),
                    img_96,
                    bbox: tight_box,
                    ink_ratio,
                });
            }
        }
    }

    // 4. Build annotated preview & contact sheet
    let mut annotated = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = clean_gray.get_pixel(x, y).0[0];
            annotated.put_pixel(x, y, Rgb([v, v, v]));
        }
    }
    for b in &boxes {
        draw_rect(&mut annotated, *b, Rgb([34, 175, 76]), 2);
    }
    let contact_sheet = build_contact_sheet(&glyphs, opts.glyph_size);

    Ok(ScannedHandwritingPage {
        rectified,
        used_template_grid: use_template,
        glyphs,
        annotated_preview: annotated,
        contact_sheet,
    })
}

/// Removes uneven lighting/shadows and light-colored grid lines, returning crisp black ink (`0`)
/// on pure white (`255`) while preserving smooth anti-aliased pen edges.
fn extract_clean_ink_page(img: &RgbImage, drop_colored_grid: bool) -> GrayImage {
    let (w, h) = img.dimensions();
    let n = (w as usize) * (h as usize);
    let mut luma = vec![255.0_f32; n];
    let mut is_grid = vec![false; n];

    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y).0;
            let (r, g, b) = (i16::from(p[0]), i16::from(p[1]), i16::from(p[2]));
            let idx = (y as usize) * (w as usize) + (x as usize);
            // Suppress light-cyan/blue or light-red printed grid lines while keeping black/dark ink
            let drop = drop_colored_grid
                && (((b - r) >= 22 && r >= 115)
                    || ((r - b) >= 35 && g >= 120 && b >= 110)
                    || ((b - r) >= 18 && g >= 160 && b >= 185));
            if drop {
                is_grid[idx] = true;
                luma[idx] = 255.0;
            } else {
                luma[idx] =
                    0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
            }
        }
    }

    // Estimate smooth local paper illumination envelope via 2-pass separable box blur
    let radius = ((w.min(h) / 42) as usize).clamp(14, 42);
    let bg1 = separable_box_blur(&luma, w as usize, h as usize, radius);
    let bg = separable_box_blur(&bg1, w as usize, h as usize, radius);

    // Normalized ink darkness in [0, 1]
    let mut dark = vec![0.0_f32; n];
    let mut hist = [0_u64; 256];
    for i in 0..n {
        if is_grid[i] {
            continue;
        }
        let denom = bg[i].max(48.0);
        let d = ((bg[i] - luma[i]) / denom).clamp(0.0, 1.0);
        dark[i] = d;
        let bin = (d * 255.0).round() as usize;
        hist[bin.min(255)] += 1;
    }

    // Otsu threshold on darkness histogram, clamped to a safe pen-ink range
    let otsu = otsu_threshold_u8(&hist) as f32 / 255.0;
    let thr = otsu.clamp(0.11, 0.42);
    let t_lo = (thr * 0.58).max(0.06);
    let t_hi = (thr * 1.25).min(0.65);
    let inv_span = 1.0 / (t_hi - t_lo).max(0.05);

    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let d = dark[(y as usize) * (w as usize) + (x as usize)];
            let ink = ((d - t_lo) * inv_span).clamp(0.0, 1.0);
            let v = ((1.0 - ink) * 255.0).round() as u8;
            out.put_pixel(x, y, Luma([v]));
        }
    }
    out
}

fn separable_box_blur(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0_f32; w * h];
    let mut dst = vec![0.0_f32; w * h];
    // Horizontal pass with prefix sums
    let mut pref = vec![0.0_f32; w + 1];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        pref[0] = 0.0;
        for x in 0..w {
            pref[x + 1] = pref[x] + row[x];
        }
        let out_row = &mut tmp[y * w..(y + 1) * w];
        for (x, slot) in out_row.iter_mut().enumerate() {
            let lo = x.saturating_sub(r);
            let hi = (x + r + 1).min(w);
            *slot = (pref[hi] - pref[lo]) / ((hi - lo) as f32);
        }
    }
    // Vertical pass
    let mut pref_v = vec![0.0_f32; h + 1];
    for x in 0..w {
        pref_v[0] = 0.0;
        for y in 0..h {
            pref_v[y + 1] = pref_v[y] + tmp[y * w + x];
        }
        for y in 0..h {
            let lo = y.saturating_sub(r);
            let hi = (y + r + 1).min(h);
            dst[y * w + x] = (pref_v[hi] - pref_v[lo]) / ((hi - lo) as f32);
        }
    }
    dst
}

fn otsu_threshold_u8(hist: &[u64; 256]) -> usize {
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return 48;
    }
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| (i as f64) * (c as f64))
        .sum();
    let mut w_b = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut best_var = -1.0_f64;
    let mut best_t = 48_usize;
    let tot_f = total as f64;
    for (t, &cnt) in hist.iter().enumerate() {
        w_b += cnt as f64;
        if w_b <= 0.0 {
            continue;
        }
        let w_f = tot_f - w_b;
        if w_f <= 0.0 {
            break;
        }
        sum_b += (t as f64) * (cnt as f64);
        let m_b = sum_b / w_b;
        let m_f = (sum_all - sum_b) / w_f;
        let diff = m_b - m_f;
        let var = w_b * w_f * diff * diff;
        if var > best_var {
            best_var = var;
            best_t = t;
        }
    }
    best_t
}

/// Detects the 4 dark corner fiducial squares of a calibration sheet (top-left, top-right,
/// bottom-right, bottom-left). Returns `None` for freeform photos without fiducials.
fn detect_four_corner_fiducials(photo: &RgbImage) -> Option<[(f64, f64); 4]> {
    let (w, h) = photo.dimensions();
    if w < 200 || h < 200 {
        return None;
    }
    let clean = extract_clean_ink_page(photo, false);
    let qw = w / 3;
    let qh = h / 3;
    let quadrants = [
        PixelBox {
            x0: 0,
            y0: 0,
            x1: qw,
            y1: qh,
        },
        PixelBox {
            x0: w - qw,
            y0: 0,
            x1: w,
            y1: qh,
        },
        PixelBox {
            x0: w - qw,
            y0: h - qh,
            x1: w,
            y1: h,
        },
        PixelBox {
            x0: 0,
            y0: h - qh,
            x1: qw,
            y1: h,
        },
    ];
    let min_side = (w.min(h) as f64 * 0.014).max(8.0);
    let max_side = w.min(h) as f64 * 0.09;
    let mut found = [(0.0_f64, 0.0_f64); 4];

    for (qi, qbox) in quadrants.iter().enumerate() {
        let comps = find_components_in_region(&clean, *qbox, 128);
        // Pick the most square, dense dark blob nearest the outer corner
        let corner_ref = match qi {
            0 => (0.0_f64, 0.0_f64),
            1 => (f64::from(w), 0.0_f64),
            2 => (f64::from(w), f64::from(h)),
            _ => (0.0_f64, f64::from(h)),
        };
        let mut best: Option<(f64, (f64, f64))> = None;
        for (bb, area) in comps {
            let bw = f64::from(bb.x1 - bb.x0);
            let bh = f64::from(bb.y1 - bb.y0);
            if bw < min_side || bh < min_side || bw > max_side || bh > max_side {
                continue;
            }
            let aspect = bw / bh.max(1.0);
            let fill = (area as f64) / (bw * bh).max(1.0);
            if !(0.68..=1.45).contains(&aspect) || fill < 0.72 {
                continue;
            }
            let cx = f64::from(bb.x0) + bw * 0.5;
            let cy = f64::from(bb.y0) + bh * 0.5;
            let dist = ((cx - corner_ref.0).powi(2) + (cy - corner_ref.1).powi(2)).sqrt();
            if best.is_none_or(|(bd, _)| dist < bd) {
                best = Some((dist, (cx, cy)));
            }
        }
        found[qi] = best?.1;
    }
    Some(found)
}

/// Solves 3×3 homography `H` mapping `src[i] -> dst[i]` (`h22 = 1.0`) via Gaussian elimination.
fn solve_homography(src: &[(f64, f64); 4], dst: &[(f64, f64); 4]) -> Option<[f64; 9]> {
    let mut a = [[0.0_f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = src[i];
        let (u, v) = dst[i];
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    for col in 0..8 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                piv = r;
            }
        }
        if best < 1e-10 {
            return None;
        }
        a.swap(col, piv);
        let div = a[col][col];
        for cell in a[col].iter_mut().skip(col) {
            *cell /= div;
        }
        for r in 0..8 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            for c in col..9 {
                a[r][c] -= f * a[col][c];
            }
        }
    }
    Some([
        a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8], 1.0,
    ])
}

fn warp_perspective_rgb(src: &RgbImage, h_inv: &[f64; 9], out_w: u32, out_h: u32) -> RgbImage {
    let (sw, sh) = src.dimensions();
    let mut dst = RgbImage::from_pixel(out_w, out_h, Rgb([255, 255, 255]));
    for y in 0..out_h {
        let fy = f64::from(y);
        for x in 0..out_w {
            let fx = f64::from(x);
            let w_den = h_inv[6] * fx + h_inv[7] * fy + h_inv[8];
            if w_den.abs() < 1e-9 {
                continue;
            }
            let sx = (h_inv[0] * fx + h_inv[1] * fy + h_inv[2]) / w_den;
            let sy = (h_inv[3] * fx + h_inv[4] * fy + h_inv[5]) / w_den;
            if sx < 0.0 || sy < 0.0 || sx >= f64::from(sw - 1) || sy >= f64::from(sh - 1) {
                continue;
            }
            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let lx = (sx - f64::from(x0)) as f32;
            let ly = (sy - f64::from(y0)) as f32;
            let p00 = src.get_pixel(x0, y0).0;
            let p10 = src.get_pixel(x0 + 1, y0).0;
            let p01 = src.get_pixel(x0, y0 + 1).0;
            let p11 = src.get_pixel(x0 + 1, y0 + 1).0;
            let mut rgb = [0_u8; 3];
            for c in 0..3 {
                let top = f32::from(p00[c]) * (1.0 - lx) + f32::from(p10[c]) * lx;
                let bot = f32::from(p01[c]) * (1.0 - lx) + f32::from(p11[c]) * lx;
                rgb[c] = (top * (1.0 - ly) + bot * ly).round().clamp(0.0, 255.0) as u8;
            }
            dst.put_pixel(x, y, Rgb(rgb));
        }
    }
    dst
}

fn find_components_in_region(
    gray: &GrayImage,
    region: PixelBox,
    dark_thr: u8,
) -> Vec<(PixelBox, usize)> {
    let rw = (region.x1 - region.x0) as usize;
    let rh = (region.y1 - region.y0) as usize;
    let mut visited = vec![false; rw * rh];
    let mut stack = Vec::new();
    let mut out = Vec::new();

    for ly in 0..rh {
        for lx in 0..rw {
            let idx = ly * rw + lx;
            if visited[idx] {
                continue;
            }
            let gx = region.x0 + lx as u32;
            let gy = region.y0 + ly as u32;
            if gray.get_pixel(gx, gy).0[0] >= dark_thr {
                continue;
            }
            visited[idx] = true;
            stack.push((lx, ly));
            let (mut x0, mut y0, mut x1, mut y1) = (lx, ly, lx + 1, ly + 1);
            let mut area = 0_usize;
            while let Some((cx, cy)) = stack.pop() {
                area += 1;
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx + 1);
                y1 = y1.max(cy + 1);
                for dy in -1_isize..=1 {
                    for dx in -1_isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as isize + dx;
                        let ny = cy as isize + dy;
                        if nx < 0 || ny < 0 || nx >= rw as isize || ny >= rh as isize {
                            continue;
                        }
                        let (ux, uy) = (nx as usize, ny as usize);
                        let nidx = uy * rw + ux;
                        if !visited[nidx]
                            && gray
                                .get_pixel(region.x0 + ux as u32, region.y0 + uy as u32)
                                .0[0]
                                < dark_thr
                        {
                            visited[nidx] = true;
                            stack.push((ux, uy));
                        }
                    }
                }
            }
            out.push((
                PixelBox {
                    x0: region.x0 + x0 as u32,
                    y0: region.y0 + y0 as u32,
                    x1: region.x0 + x1 as u32,
                    y1: region.y0 + y1 as u32,
                },
                area,
            ));
        }
    }
    out
}

/// Segments freeform (unguided) handwritten Hanzi into reading-order character bounding boxes.
fn segment_freeform_glyphs(gray: &GrayImage) -> Vec<PixelBox> {
    let (w, h) = gray.dimensions();
    let full = PixelBox {
        x0: 0,
        y0: 0,
        x1: w,
        y1: h,
    };
    let raw = find_components_in_region(gray, full, 175);
    let max_dim = (w.min(h) as f32 * 0.35) as u32;
    let mut comps: Vec<PixelBox> = raw
        .into_iter()
        .filter_map(|(bb, area)| {
            let bw = bb.x1 - bb.x0;
            let bh = bb.y1 - bb.y0;
            if area < 10 || bw > max_dim || bh > max_dim {
                None
            } else {
                Some(bb)
            }
        })
        .collect();
    if comps.is_empty() {
        return Vec::new();
    }

    // Estimate typical character scale from upper-quartile component dimension
    let mut dims: Vec<u32> = comps
        .iter()
        .map(|b| (b.x1 - b.x0).max(b.y1 - b.y0))
        .collect();
    dims.sort_unstable();
    let char_sz = dims[(dims.len() * 3) / 4].max(20) as f32;
    let merge_gap = (char_sz * 0.24).max(4.0);
    let max_merged = char_sz * 1.48;

    // Iteratively merge strokes belonging to the same Hanzi (e.g., 氵+工, 艹+人+木, 心, 品)
    loop {
        let mut merged_any = false;
        let mut i = 0;
        while i < comps.len() {
            let mut j = i + 1;
            while j < comps.len() {
                let a = comps[i];
                let b = comps[j];
                let ux0 = a.x0.min(b.x0);
                let uy0 = a.y0.min(b.y0);
                let ux1 = a.x1.max(b.x1);
                let uy1 = a.y1.max(b.y1);
                let uw = (ux1 - ux0) as f32;
                let uh = (uy1 - uy0) as f32;

                let dx = if a.x1 < b.x0 {
                    (b.x0 - a.x1) as f32
                } else if b.x1 < a.x0 {
                    (a.x0 - b.x1) as f32
                } else {
                    0.0
                };
                let dy = if a.y1 < b.y0 {
                    (b.y0 - a.y1) as f32
                } else if b.y1 < a.y0 {
                    (a.y0 - b.y1) as f32
                } else {
                    0.0
                };

                if dx <= merge_gap && dy <= merge_gap && uw <= max_merged && uh <= max_merged {
                    comps[i] = PixelBox {
                        x0: ux0,
                        y0: uy0,
                        x1: ux1,
                        y1: uy1,
                    };
                    comps.swap_remove(j);
                    merged_any = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
        if !merged_any {
            break;
        }
    }

    // Filter tiny residual specks/punctuation
    let min_char = (char_sz * 0.28).max(8.0) as u32;
    comps.retain(|b| (b.x1 - b.x0).max(b.y1 - b.y0) >= min_char);

    // Sort into reading order: group into horizontal rows, then left-to-right within each row
    comps.sort_by_key(|b| (b.y0 + b.y1) / 2);
    let mut rows: Vec<Vec<PixelBox>> = Vec::new();
    let row_tol = (char_sz * 0.60) as u32;
    for b in comps {
        let cy = (b.y0 + b.y1) / 2;
        if let Some(last_row) = rows.last_mut() {
            let ref_cy = (last_row[0].y0 + last_row[0].y1) / 2;
            if cy.abs_diff(ref_cy) <= row_tol {
                last_row.push(b);
                continue;
            }
        }
        rows.push(vec![b]);
    }
    let mut ordered = Vec::new();
    for mut row in rows {
        row.sort_by_key(|b| b.x0);
        ordered.extend(row);
    }
    ordered
}

/// Crops the tight ink region inside `cell`, removes isolated tiny dust specks, and centers the
/// glyph onto a pure-white `size x size` square preserving aspect ratio & natural stroke weight.
fn normalize_glyph_crop(
    gray: &GrayImage,
    cell: PixelBox,
    size: usize,
) -> Option<(Vec<u8>, PixelBox, f32)> {
    let comps = find_components_in_region(gray, cell, 195);
    let kept: Vec<PixelBox> = comps
        .into_iter()
        .filter_map(|(bb, area)| (area >= 6).then_some(bb))
        .collect();
    if kept.is_empty() {
        return None;
    }
    let mut x0 = u32::MAX;
    let mut y0 = u32::MAX;
    let mut x1 = 0_u32;
    let mut y1 = 0_u32;
    for b in &kept {
        x0 = x0.min(b.x0);
        y0 = y0.min(b.y0);
        x1 = x1.max(b.x1);
        y1 = y1.max(b.y1);
    }
    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw < 3 || bh < 3 {
        return None;
    }

    let pad = 2_u32;
    let cx0 = x0.saturating_sub(pad).max(cell.x0);
    let cy0 = y0.saturating_sub(pad).max(cell.y0);
    let cx1 = (x1 + pad).min(cell.x1);
    let cy1 = (y1 + pad).min(cell.y1);
    let cw = cx1 - cx0;
    let ch = cy1 - cy0;

    let mut crop = GrayImage::from_pixel(cw, ch, Luma([255]));
    for y in 0..ch {
        for x in 0..cw {
            crop.put_pixel(x, y, *gray.get_pixel(cx0 + x, cy0 + y));
        }
    }

    // Target 74% fill on the longer axis so margins match Stage 9 Natural Em-Box glyphs
    let target_max = ((size as f32) * 0.74).round() as u32;
    let scale = (target_max as f32) / (cw.max(ch) as f32);
    let nw = ((cw as f32) * scale).round().clamp(1.0, size as f32) as u32;
    let nh = ((ch as f32) * scale).round().clamp(1.0, size as f32) as u32;
    let resized = image::imageops::resize(&crop, nw, nh, FilterType::CatmullRom);

    let mut out = vec![255_u8; size * size];
    let ox = (size as u32 - nw) / 2;
    let oy = (size as u32 - nh) / 2;
    let mut ink_px = 0_usize;
    for y in 0..nh {
        for x in 0..nw {
            let v = resized.get_pixel(x, y).0[0];
            if v < 160 {
                ink_px += 1;
            }
            out[((oy + y) as usize) * size + ((ox + x) as usize)] = v;
        }
    }
    let ink_ratio = (ink_px as f32) / ((size * size) as f32);
    if ink_ratio < 0.015 {
        return None;
    }
    Some((
        out,
        PixelBox {
            x0: cx0,
            y0: cy0,
            x1: cx1,
            y1: cy1,
        },
        ink_ratio,
    ))
}

fn draw_rect(img: &mut RgbImage, b: PixelBox, color: Rgb<u8>, thickness: u32) {
    let (w, h) = img.dimensions();
    for t in 0..thickness {
        let x0 = b.x0.saturating_sub(t).min(w.saturating_sub(1));
        let y0 = b.y0.saturating_sub(t).min(h.saturating_sub(1));
        let x1 = (b.x1 + t).min(w.saturating_sub(1));
        let y1 = (b.y1 + t).min(h.saturating_sub(1));
        for x in x0..=x1 {
            img.put_pixel(x, y0, color);
            img.put_pixel(x, y1, color);
        }
        for y in y0..=y1 {
            img.put_pixel(x0, y, color);
            img.put_pixel(x1, y, color);
        }
    }
}

fn build_contact_sheet(glyphs: &[ExtractedGlyph], size: usize) -> RgbImage {
    let cols = 8_usize.min(glyphs.len().max(1));
    let rows = glyphs.len().div_ceil(cols).max(1);
    let cell = size as u32 + 6;
    let mut sheet = RgbImage::from_pixel(
        cols as u32 * cell + 8,
        rows as u32 * cell + 8,
        Rgb([240, 238, 232]),
    );
    for (i, g) in glyphs.iter().enumerate() {
        let r = (i / cols) as u32;
        let c = (i % cols) as u32;
        let ox = 4 + c * cell + 3;
        let oy = 4 + r * cell + 3;
        for y in 0..size as u32 {
            for x in 0..size as u32 {
                let v = g.img_96[(y as usize) * size + (x as usize)];
                sheet.put_pixel(ox + x, oy + y, Rgb([v, v, v]));
            }
        }
    }
    sheet
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_roundtrip_guided_sheet_through_perspective_skew_and_shadow() -> Result<()> {
        let chars: Vec<char> = DEFAULT_CALIBRATION_CHARS.chars().take(16).collect();
        let mut sheet = generate_calibration_sheet(None, &chars, 8);

        // Paint synthetic handwritten cross/stroke ink into all 16 grid cells
        let grid_w = SHEET_WIDTH - 2 * GRID_MARGIN_X;
        let grid_h = SHEET_HEIGHT - GRID_TOP - GRID_MARGIN_BOTTOM;
        let cell = (grid_w / 8).min(grid_h / 2);
        let x0 = (SHEET_WIDTH - cell * 8) / 2;
        let y0 = GRID_TOP + (grid_h - cell * 2) / 2;
        for idx in 0..16_u32 {
            let r = idx / 8;
            let c = idx % 8;
            let cx = x0 + c * cell + cell / 2;
            let cy = y0 + r * cell + cell / 2;
            for d in -35_i32..=35 {
                for t in -3_i32..=3 {
                    sheet.put_pixel(
                        (cx as i32 + d) as u32,
                        (cy as i32 + t) as u32,
                        Rgb([20, 20, 25]),
                    );
                    sheet.put_pixel(
                        (cx as i32 + t) as u32,
                        (cy as i32 + d) as u32,
                        Rgb([20, 20, 25]),
                    );
                }
            }
        }

        // Simulate smartphone camera perspective skew + uneven warm shadow lighting
        let src_pts = [
            (FIDUCIAL_INSET, FIDUCIAL_INSET),
            (f64::from(SHEET_WIDTH) - FIDUCIAL_INSET, FIDUCIAL_INSET),
            (
                f64::from(SHEET_WIDTH) - FIDUCIAL_INSET,
                f64::from(SHEET_HEIGHT) - FIDUCIAL_INSET,
            ),
            (FIDUCIAL_INSET, f64::from(SHEET_HEIGHT) - FIDUCIAL_INSET),
        ];
        let skewed_pts = [
            (110.0, 95.0),
            (1470.0, 125.0),
            (1520.0, 1890.0),
            (85.0, 1920.0),
        ];
        let h_inv = solve_homography(&skewed_pts, &src_pts).expect("homography");
        let mut photo = warp_perspective_rgb(&sheet, &h_inv, SHEET_WIDTH, SHEET_HEIGHT);
        for y in 0..SHEET_HEIGHT {
            let shade = 0.62 + 0.35 * (f32::from(y as u16) / (SHEET_HEIGHT as f32));
            for x in 0..SHEET_WIDTH {
                let p = photo.get_pixel(x, y).0;
                photo.put_pixel(
                    x,
                    y,
                    Rgb([
                        (f32::from(p[0]) * shade) as u8,
                        (f32::from(p[1]) * shade * 0.96) as u8,
                        (f32::from(p[2]) * shade * 0.88) as u8,
                    ]),
                );
            }
        }

        let scanned = scan_handwriting_page(
            &photo,
            &ScanOptions {
                grid_cols: Some(8),
                grid_rows: Some(2),
                labels: chars,
                ..ScanOptions::default()
            },
        )?;
        assert!(
            scanned.rectified,
            "4-corner fiducials should rectify skewed photo"
        );
        assert!(scanned.used_template_grid);
        assert_eq!(
            scanned.glyphs.len(),
            16,
            "all 16 glyphs must be cleanly extracted"
        );
        assert!(
            scanned
                .glyphs
                .iter()
                .all(|g| g.ink_ratio > 0.04 && g.ink_ratio < 0.40)
        );
        Ok(())
    }

    #[test]
    fn test_should_segment_freeform_notebook_glyphs_in_reading_order() -> Result<()> {
        let mut page = RgbImage::from_pixel(640, 360, Rgb([242, 236, 224]));
        // Draw 2 rows x 3 freeform characters (each composed of 2 separate strokes!)
        let centers = [
            (110_u32, 95_u32),
            (280, 98),
            (460, 92),
            (115, 240),
            (285, 244),
            (455, 238),
        ];
        for (cx, cy) in centers {
            for y in cy - 28..cy + 28 {
                for x in cx - 22..cx - 14 {
                    page.put_pixel(x, y, Rgb([30, 32, 38]));
                }
            }
            for x in cx - 8..cx + 26 {
                for y in cy - 4..cy + 4 {
                    page.put_pixel(x, y, Rgb([30, 32, 38]));
                }
            }
        }
        let scanned = scan_handwriting_page(
            &page,
            &ScanOptions {
                no_rectify: true,
                labels: "永和春风山水".chars().collect(),
                ..ScanOptions::default()
            },
        )?;
        assert!(!scanned.rectified);
        assert!(!scanned.used_template_grid);
        assert_eq!(scanned.glyphs.len(), 6);
        assert_eq!(scanned.glyphs[0].ch, Some('永'));
        assert_eq!(scanned.glyphs[5].ch, Some('水'));
        // Verify strict row-major reading order
        assert!(scanned.glyphs[0].bbox.x0 < scanned.glyphs[1].bbox.x0);
        assert!(scanned.glyphs[1].bbox.x0 < scanned.glyphs[2].bbox.x0);
        assert!(scanned.glyphs[2].bbox.y1 < scanned.glyphs[3].bbox.y0);
        Ok(())
    }
}
