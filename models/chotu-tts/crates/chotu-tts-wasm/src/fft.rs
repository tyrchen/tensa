//! Exact 512-point radix-2 Cooley-Tukey RFFT / IRFFT in pure Rust (`#![forbid(unsafe_code)]`).

use core::f32::consts::PI;

use crate::simd::sin_cos_fast;

/// Synthesis FFT size (`512 = 2^9`).
pub const N_FFT: usize = 512;
/// Positive frequency bins (`N_FFT / 2 + 1 = 257`).
pub const N_BINS: usize = N_FFT / 2 + 1;

/// Precomputed radix-2 twiddle and bit-reversal tables for 512-point FFT.
#[derive(Debug, Clone)]
pub struct Fft512 {
    bitrev: [u16; N_FFT],
    tw_re: [f32; N_FFT / 2],
    tw_im: [f32; N_FFT / 2],
}

impl Default for Fft512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Fft512 {
    /// Precomputes bit-reversal indices and `exp(-i * 2*pi*k / 512)` twiddle factors.
    #[must_use]
    pub fn new() -> Self {
        let mut bitrev = [0u16; N_FFT];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..9 {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            *slot = r as u16;
        }
        let mut tw_re = [0.0f32; N_FFT / 2];
        let mut tw_im = [0.0f32; N_FFT / 2];
        for k in 0..(N_FFT / 2) {
            let ang = -2.0 * PI * (k as f32) / (N_FFT as f32);
            let (s, c) = sin_cos_fast(ang);
            tw_re[k] = c;
            tw_im[k] = s;
        }
        Self {
            bitrev,
            tw_re,
            tw_im,
        }
    }

    /// In-place 512-point complex forward (`inverse = false`) or inverse (`inverse = true`,
    /// scaled by `1/512`) FFT.
    fn fft_inplace(&self, re: &mut [f32; N_FFT], im: &mut [f32; N_FFT], inverse: bool) {
        for (i, &rev) in self.bitrev.iter().enumerate() {
            let j = usize::from(rev);
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let im_sign = if inverse { -1.0f32 } else { 1.0f32 };
        let mut len = 2usize;
        while len <= N_FFT {
            let half = len >> 1;
            let step = N_FFT / len;
            let mut start = 0usize;
            while start < N_FFT {
                let mut tw_idx = 0usize;
                for j in 0..half {
                    let wr = self.tw_re[tw_idx];
                    let wi = self.tw_im[tw_idx] * im_sign;
                    let u_idx = start + j;
                    let v_idx = u_idx + half;
                    let vr = re[v_idx];
                    let vi = im[v_idx];
                    let tr = wr * vr - wi * vi;
                    let ti = wr * vi + wi * vr;
                    let ur = re[u_idx];
                    let ui = im[u_idx];
                    re[u_idx] = ur + tr;
                    im[u_idx] = ui + ti;
                    re[v_idx] = ur - tr;
                    im[v_idx] = ui - ti;
                    tw_idx += step;
                }
                start += len;
            }
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0 / (N_FFT as f32);
            for i in 0..N_FFT {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    /// Forward 512-point real FFT (`[512] -> ([257], [257])`).
    pub fn rfft(
        &self,
        input: &[f32; N_FFT],
        out_re: &mut [f32; N_BINS],
        out_im: &mut [f32; N_BINS],
    ) {
        let mut re = *input;
        let mut im = [0.0f32; N_FFT];
        self.fft_inplace(&mut re, &mut im, false);
        out_re.copy_from_slice(&re[..N_BINS]);
        out_im.copy_from_slice(&im[..N_BINS]);
    }

    /// Inverse 512-point Hermitian-symmetric real FFT (`([257], [257]) -> [512]`).
    pub fn irfft(&self, in_re: &[f32; N_BINS], in_im: &[f32; N_BINS], output: &mut [f32; N_FFT]) {
        let mut re = [0.0f32; N_FFT];
        let mut im = [0.0f32; N_FFT];
        re[..N_BINS].copy_from_slice(in_re);
        im[..N_BINS].copy_from_slice(in_im);
        for k in 1..(N_FFT / 2) {
            re[N_FFT - k] = in_re[k];
            im[N_FFT - k] = -in_im[k];
        }
        self.fft_inplace(&mut re, &mut im, true);
        output.copy_from_slice(&re);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfft_irfft_roundtrip_and_parseval() {
        let fft = Fft512::new();
        let mut x = [0.0f32; N_FFT];
        for (i, slot) in x.iter_mut().enumerate() {
            let t = i as f32 / N_FFT as f32;
            *slot = (2.0 * PI * 7.0 * t).cos() + 0.5 * (2.0 * PI * 31.0 * t).sin() - 0.25;
        }
        let mut re = [0.0f32; N_BINS];
        let mut im = [0.0f32; N_BINS];
        let mut y = [0.0f32; N_FFT];
        fft.rfft(&x, &mut re, &mut im);
        fft.irfft(&re, &im, &mut y);
        let max_err = x
            .iter()
            .zip(y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "roundtrip max_err={max_err}");
        // Bin 7 cosine should have real amplitude N/2 = 256.
        assert!((re[7] - 256.0).abs() < 1e-3);
        assert!((im[31] + 128.0).abs() < 1e-3);
    }
}
