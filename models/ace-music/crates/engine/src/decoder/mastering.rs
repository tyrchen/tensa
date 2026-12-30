//! BS.1770 `-16 LUFS` integrated loudness normalization, 4x oversampled 271-tap Hann-sinc
//! exponential-knee soft clipping, and 24-bit stereo WAV encoding (`clade:RES-186` §1.5).

use std::io::Write;

use rayon::prelude::*;

use crate::{
    core::SAMPLE_RATE,
    decoder::error::{DecoderError, DecoderResult},
};

/// Target integrated loudness in LUFS (`vendors/ACE-Music-V1-Flash/acemusic/audio_output.py:13`).
pub const TARGET_LUFS: f64 = -16.0;
/// 100 ms loudness hop at 48 kHz (`4800` samples).
const LOUDNESS_HOP: usize = 4_800;

/// Two cascaded BS.1770 K-Weighting biquad SOS sections at 48 kHz (`[b0, b1, b2, a1, a2]`).
const K_WEIGHT_SOS: [[f64; 5]; 2] = [
    [
        1.535_124_859_586_97,
        -2.691_696_189_406_38,
        1.198_392_810_852_85,
        -1.690_659_293_182_41,
        0.732_480_774_215_85,
    ],
    [1.0, -2.0, 1.0, -1.990_047_454_833_98, 0.990_072_250_366_21],
];

fn apply_biquad_sos(samples: &[f32], sos: [f64; 5]) -> Vec<f64> {
    let [b0, b1, b2, a1, a2] = sos;
    let mut out = Vec::with_capacity(samples.len());
    let mut z1 = 0.0f64;
    let mut z2 = 0.0f64;
    for &s in samples {
        let x = f64::from(s);
        let y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        out.push(y);
    }
    out
}

fn apply_biquad_sos_f64(samples: &[f64], sos: [f64; 5]) -> Vec<f64> {
    let [b0, b1, b2, a1, a2] = sos;
    let mut out = Vec::with_capacity(samples.len());
    let mut z1 = 0.0f64;
    let mut z2 = 0.0f64;
    for &x in samples {
        let y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        out.push(y);
    }
    out
}

/// Measures BS.1770 integrated loudness (LUFS) of 48 kHz stereo channels `(left, right)`.
/// Returns `None` if no 400 ms block exceeds the `-70 LUFS` absolute gate (silent signal).
#[must_use]
pub fn integrated_loudness_lufs(left: &[f32], right: &[f32]) -> Option<f64> {
    let len = left.len().min(right.len());
    if len == 0 {
        return None;
    }
    let min_len = 4 * LOUDNESS_HOP;
    let padded_len = len.max(min_len);
    let mut l_pad = vec![0.0f32; padded_len];
    let mut r_pad = vec![0.0f32; padded_len];
    if let (Some(dl), Some(sl)) = (l_pad.get_mut(..len), left.get(..len)) {
        dl.copy_from_slice(sl);
    }
    if let (Some(dr), Some(sr)) = (r_pad.get_mut(..len), right.get(..len)) {
        dr.copy_from_slice(sr);
    }

    let (l2, r2) = rayon::join(
        || {
            let l1 = apply_biquad_sos(&l_pad, K_WEIGHT_SOS[0]);
            apply_biquad_sos_f64(&l1, K_WEIGHT_SOS[1])
        },
        || {
            let r1 = apply_biquad_sos(&r_pad, K_WEIGHT_SOS[0]);
            apply_biquad_sos_f64(&r1, K_WEIGHT_SOS[1])
        },
    );

    let num_hops = padded_len / LOUDNESS_HOP;
    if num_hops < 4 {
        return None;
    }
    let mut hop_energies = Vec::with_capacity(num_hops);
    #[allow(clippy::cast_precision_loss)]
    let inv_hop = 1.0 / (LOUDNESS_HOP as f64);
    for h in 0..num_hops {
        let start = h * LOUDNESS_HOP;
        let mut energy = 0.0f64;
        if let (Some(ls), Some(rs)) = (
            l2.get(start..start + LOUDNESS_HOP),
            r2.get(start..start + LOUDNESS_HOP),
        ) {
            for (&lv, &rv) in ls.iter().zip(rs.iter()) {
                energy += lv * lv + rv * rv;
            }
        }
        hop_energies.push(energy * inv_hop);
    }

    let abs_gate = 10.0f64.powf((-70.0 + 0.691) / 10.0);
    let mut audible = Vec::new();
    for win in hop_energies.windows(4) {
        let block_energy = 0.25 * win.iter().sum::<f64>();
        if block_energy > abs_gate {
            audible.push(block_energy);
        }
    }
    if audible.is_empty() {
        return None;
    }

    #[allow(clippy::cast_precision_loss)]
    let audible_mean = audible.iter().sum::<f64>() / (audible.len() as f64);
    let rel_gate = audible_mean * 0.1;
    let mut gated_sum = 0.0f64;
    let mut gated_count = 0usize;
    for &e in &audible {
        if e >= rel_gate {
            gated_sum += e;
            gated_count += 1;
        }
    }
    if gated_count == 0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let gated_mean = gated_sum / (gated_count as f64);
    Some(-0.691 + 10.0 * gated_mean.log10())
}

/// Computes the linear gain factor to bring stereo 48 kHz audio to [`TARGET_LUFS`] (`-16.0 LUFS`).
#[must_use]
pub fn integrated_loudness_gain(left: &[f32], right: &[f32]) -> f32 {
    let Some(lufs) = integrated_loudness_lufs(left, right) else {
        return 1.0;
    };
    #[allow(clippy::cast_possible_truncation)]
    let gain = 10.0f64.powf((TARGET_LUFS - lufs) / 20.0) as f32;
    if gain.is_finite() && gain > 0.0 {
        gain
    } else {
        1.0
    }
}

/// Builds the 271-tap Hann-windowed sinc FIR used by upstream 4x oversampled soft clipping
/// (`vendors/ACE-Music-V1-Flash/acemusic/audio_output.py:23-25`).
#[must_use]
fn oversample_fir_271() -> Vec<f32> {
    let mut taps = Vec::with_capacity(271);
    for idx in -135i32..=135i32 {
        let phase = f64::from(idx) * (0.95 / 4.0);
        let sinc = if phase.abs() < 1e-12 {
            1.0
        } else {
            let x = std::f64::consts::PI * phase;
            x.sin() / x
        };
        let win_arg = phase.clamp(-32.0, 32.0) * std::f64::consts::PI / 64.0;
        let win = win_arg.cos().powi(2);
        #[allow(clippy::cast_possible_truncation)]
        taps.push((sinc * win * (0.95 / 4.0)) as f32);
    }
    taps
}

/// Applies 4x oversampled exponential-knee soft clipping (`knee = -2 dB`, `threshold = -0.01 dB`)
/// to a single channel after multiplying by `gain`, returning samples strictly clamped to `[-1,
/// 1]`.
#[must_use]
pub fn soft_clip_channel_4x(input: &[f32], gain: f32) -> Vec<f32> {
    if input.is_empty() {
        return Vec::new();
    }
    let fir = oversample_fir_271();
    let fir_len = fir.len(); // 271
    let half_fir = fir_len / 2; // 135
    let n = input.len();
    let up_len = n * 4;

    // Pre-scale input once so all 4 polyphase convolutions read contiguous scaled samples.
    let scaled: Vec<f32> = input.par_iter().map(|&s| s * gain).collect();

    // Pre-pack the 4 contiguous polyphase FIR banks (ordered by increasing `src_idx` offset) so
    // the interior loop is a branchless contiguous dot product that auto-vectorizes to NEON/AVX.
    struct PolyBank {
        offset_min: isize,
        taps: Vec<f32>,
    }
    let banks: [PolyBank; 4] = std::array::from_fn(|r| {
        let phase = (r + half_fir) % 4;
        let mut pairs: Vec<(isize, f32)> = Vec::with_capacity(68);
        let mut k = phase;
        while k < fir_len {
            let delta = ((r + half_fir) as isize - k as isize) / 4;
            let h = fir.get(k).copied().unwrap_or(0.0) * 4.0;
            pairs.push((delta, h));
            k += 4;
        }
        pairs.sort_by_key(|&(delta, _)| delta);
        let offset_min = pairs.first().map_or(0, |&(d, _)| d);
        let taps = pairs.into_iter().map(|(_, h)| h).collect();
        PolyBank { offset_min, taps }
    });
    let safe_margin = 35usize; // max |delta| <= 34

    // 4x polyphase upsample + fused exponential-knee soft clip in parallel chunks.
    let threshold = 10.0f32.powf(-0.01 / 20.0);
    let knee = 10.0f32.powf(-2.0 / 20.0);
    let room = threshold - knee;
    let inv_room = 1.0f32 / room;

    let mut up = vec![0.0f32; up_len];
    up.par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(m, dst4)| {
            let interior = m >= safe_margin && m + safe_margin < n;
            for r in 0..4 {
                let bank = &banks[r];
                let mut acc = 0.0f32;
                if interior {
                    let start = (m as isize + bank.offset_min) as usize;
                    if let Some(src_slice) = scaled.get(start..start + bank.taps.len()) {
                        for (&s, &h) in src_slice.iter().zip(bank.taps.iter()) {
                            acc = s.mul_add(h, acc);
                        }
                    }
                } else {
                    for (t, &h) in bank.taps.iter().enumerate() {
                        let idx = m as isize + bank.offset_min + t as isize;
                        if idx >= 0 && (idx as usize) < n {
                            acc = scaled[idx as usize].mul_add(h, acc);
                        }
                    }
                }
                let ax = acc.abs();
                if ax > knee {
                    let clipped = threshold - room * (-(ax - knee) * inv_room).exp();
                    acc = acc.signum() * clipped;
                }
                dst4[r] = acc;
            }
        });

    // 4x anti-aliased downsample + hard clamp [-1.0, 1.0] in parallel chunks.
    let mut out = vec![0.0f32; n];
    out.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let center = i * 4;
        let mut acc = 0.0f32;
        if center >= half_fir && center - half_fir + fir_len <= up_len {
            let start = center - half_fir;
            if let Some(src_slice) = up.get(start..start + fir_len) {
                for (&s, &h) in src_slice.iter().zip(fir.iter()) {
                    acc = s.mul_add(h, acc);
                }
            }
        } else {
            for (k, &h) in fir.iter().enumerate() {
                if let Some(u_idx) = (center + k).checked_sub(half_fir)
                    && let Some(&s) = up.get(u_idx)
                {
                    acc = s.mul_add(h, acc);
                }
            }
        }
        *dst = acc.clamp(-1.0, 1.0);
    });
    out
}

/// Applies BS.1770 `-16 LUFS` normalization + 4x oversampled soft clipping to stereo 48 kHz PCM.
#[must_use]
pub fn master_stereo_pcm(left: &[f32], right: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let gain = integrated_loudness_gain(left, right);
    rayon::join(
        || soft_clip_channel_4x(left, gain),
        || soft_clip_channel_4x(right, gain),
    )
}

/// Writes 24-bit little-endian stereo PCM WAV (48 kHz) to `writer` matching upstream
/// `acemusic/audio_output.py:93-94`.
///
/// # Errors
/// Returns [`DecoderError::Shape`] if channel lengths mismatch or exceed WAV 32-bit RIFF limit,
/// or [`DecoderError::Io`] on write failure.
pub fn write_wav_24bit_stereo<W: Write>(
    writer: &mut W,
    left: &[f32],
    right: &[f32],
) -> DecoderResult<()> {
    if left.len() != right.len() {
        return Err(DecoderError::Shape(format!(
            "stereo channel length mismatch: left={} right={}",
            left.len(),
            right.len()
        )));
    }
    let num_frames = left.len();
    let data_bytes = num_frames
        .checked_mul(6)
        .ok_or_else(|| DecoderError::Shape("WAV byte length overflow".to_owned()))?;
    let data_bytes_u32 = u32::try_from(data_bytes)
        .map_err(|_| DecoderError::Shape("WAV exceeds 4 GiB RIFF limit".to_owned()))?;
    let riff_size = data_bytes_u32
        .checked_add(36)
        .ok_or_else(|| DecoderError::Shape("WAV RIFF chunk size overflow".to_owned()))?;

    let channels: u16 = 2;
    let bits_per_sample: u16 = 24;
    let block_align: u16 = channels * (bits_per_sample / 8); // 6
    let byte_rate: u32 = SAMPLE_RATE * u32::from(block_align);

    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_size.to_le_bytes())?;
    writer.write_all(b"WAVE")?;
    writer.write_all(b"fmt ")?;
    writer.write_all(&16u32.to_le_bytes())?;
    writer.write_all(&1u16.to_le_bytes())?; // PCM
    writer.write_all(&channels.to_le_bytes())?;
    writer.write_all(&SAMPLE_RATE.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&block_align.to_le_bytes())?;
    writer.write_all(&bits_per_sample.to_le_bytes())?;
    writer.write_all(b"data")?;
    writer.write_all(&data_bytes_u32.to_le_bytes())?;

    let mut frame_buf = [0u8; 6];
    for (&lv, &rv) in left.iter().zip(right.iter()) {
        let l_int = quantize_i24(lv);
        let r_int = quantize_i24(rv);
        let lb = l_int.to_le_bytes();
        let rb = r_int.to_le_bytes();
        frame_buf[0] = lb[0];
        frame_buf[1] = lb[1];
        frame_buf[2] = lb[2];
        frame_buf[3] = rb[0];
        frame_buf[4] = rb[1];
        frame_buf[5] = rb[2];
        writer.write_all(&frame_buf)?;
    }
    Ok(())
}

#[allow(clippy::cast_possible_truncation)]
fn quantize_i24(sample: f32) -> i32 {
    let scaled = (f64::from(sample.clamp(-1.0, 1.0)) * 8_388_608.0).round_ties_even();
    (scaled as i32).clamp(-8_388_608, 8_388_607)
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
mod tests {
    use super::*;

    #[test]
    fn test_should_normalize_loudness_near_minus_16_lufs_and_clamp_soft_clip() {
        // 1 second of 1 kHz stereo sine at -30 dBFS
        let n = 48_000usize;
        let amp = 0.03f64;
        let sine: Vec<f32> = (0..n)
            .map(|i| {
                (amp * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 48_000.0).sin()) as f32
            })
            .collect();

        let lufs_before = integrated_loudness_lufs(&sine, &sine);
        assert!(lufs_before.is_some());
        let (ml, mr) = master_stereo_pcm(&sine, &sine);
        let lufs_after = integrated_loudness_lufs(&ml, &mr);
        assert!(lufs_after.is_some());
        if let Some(lufs) = lufs_after {
            assert!(
                (lufs - TARGET_LUFS).abs() < 0.25,
                "mastered loudness {lufs} LUFS deviated from {TARGET_LUFS}"
            );
        }
        assert!(ml.iter().all(|&s| (-1.0..=1.0).contains(&s)));
    }

    #[test]
    fn test_should_write_valid_24bit_stereo_wav_header_and_payload() {
        let mut buf = Vec::new();
        let left = vec![0.0f32, 0.5, -0.5, 1.0];
        let right = vec![0.0f32, -0.25, 0.25, -1.0];
        assert!(write_wav_24bit_stereo(&mut buf, &left, &right).is_ok());
        assert_eq!(buf.len(), 44 + 4 * 6);
        assert_eq!(buf.get(0..4), Some(b"RIFF".as_slice()));
        assert_eq!(buf.get(8..12), Some(b"WAVE".as_slice()));
    }

    proptest::proptest! {
        #[test]
        fn test_should_always_keep_soft_clip_output_within_unit_bounds(
            samples in proptest::collection::vec(-5.0f32..5.0f32, 8..64),
            gain in 0.1f32..4.0f32,
        ) {
            let out = soft_clip_channel_4x(&samples, gain);
            proptest::prop_assert_eq!(out.len(), samples.len());
            for s in out {
                proptest::prop_assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
            }
        }
    }
}
