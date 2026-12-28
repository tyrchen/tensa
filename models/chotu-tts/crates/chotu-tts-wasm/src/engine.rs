//! Stateful streaming `Chotu-TTS v0.3` inference engine matching `StreamingChotuV03TTS`.
//!
//! Uses 4-frame register-tiled `f32x4` SIMD batch GEMM across all transformer and ConvNeXt layers,
//! plus segmented trigonometric phase recurrence in the DSP harmonic pulse synthesizer.

use core::f32::consts::TAU;

use crate::fft::{N_BINS, N_FFT};
use crate::simd::{
    axpy_f32, dot_f32, exp_fast, fma_slice, gelu_exact, layer_norm_inplace, linear_batch,
    linear_vec, ln_fast, powi_fast, sigmoid, silu, sin_cos_fast, tanh_fast,
};
use crate::weights::{
    BLK_DILATIONS, BLK_PADS, CONV_BUF_LEN, ChotuWeights, DEC_DIM, DEC_HEAD_DIM, DEC_HEADS,
    DEC_LOOKAHEAD, DEC_LOOPS, DEC_SPK_DIM, DEC_WINDOW, ENC_DIM, ENC_HEAD_DIM, ENC_HEADS,
    ENC_LOOKAHEAD, ENC_LOOPS, ENC_WINDOW, FILM_HIDDEN, FS, HOP_80HZ, LoopedBlockWeights, N_BAP,
    N_LATENT, N_MCEP, N_POS_FEAT, NOISE_FRAMES, NUM_SINKS, OLA_TAIL, PAD_ID, STEM_PAD_LEFT,
    VOC_DIM, VOC_HEAD_MID, VOC_IN_DIM, VOC_MID_DIM, VOICE_DIM,
};

const LN_EPS: f32 = 1e-5;
const SILENCE_GATE_THRESH: f32 = -9.0;
const SILENCE_GATE_SLOPE: f32 = 1.5;

/// Mutable streaming state across chunk calls.
#[derive(Debug, Clone)]
struct StreamState {
    enc_kv: Vec<f32>,
    dec_kv: Vec<f32>,
    enc_pos: i64,
    dec_pos: i64,
    stem_buf: Vec<f32>,
    conv_buf: Vec<f32>,
    phase_state: f32,
    ola_tail: [f32; OLA_TAIL],
    noise_pos: u64,
}

impl StreamState {
    fn new() -> Self {
        Self {
            enc_kv: vec![0.0; ENC_LOOPS * 2 * ENC_HEADS * ENC_WINDOW * ENC_HEAD_DIM],
            dec_kv: vec![0.0; DEC_LOOPS * 2 * DEC_HEADS * DEC_WINDOW * DEC_HEAD_DIM],
            enc_pos: 0,
            dec_pos: 0,
            stem_buf: vec![0.0; STEM_PAD_LEFT * VOC_IN_DIM],
            conv_buf: vec![0.0; CONV_BUF_LEN * VOC_DIM],
            phase_state: 0.0,
            ola_tail: [0.0; OLA_TAIL],
            noise_pos: 0,
        }
    }

    fn reset(&mut self) {
        self.enc_kv.fill(0.0);
        self.dec_kv.fill(0.0);
        self.enc_pos = 0;
        self.dec_pos = 0;
        self.stem_buf.fill(0.0);
        self.conv_buf.fill(0.0);
        self.phase_state = 0.0;
        self.ola_tail.fill(0.0);
        self.noise_pos = 0;
    }
}

/// Complete pure-Rust streaming `Chotu-TTS v0.3` engine.
#[derive(Debug, Clone)]
pub struct ChotuStreamEngine {
    w: ChotuWeights,
    st: StreamState,
}

impl ChotuStreamEngine {
    /// Constructs a new streaming engine from `.ctts` v1 binary weight bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let w = ChotuWeights::from_bytes(bytes)?;
        Ok(Self {
            w,
            st: StreamState::new(),
        })
    }

    /// Resets all 9 streaming states to zero before starting a new utterance or voice.
    pub fn reset(&mut self) {
        self.st.reset();
    }

    /// Runs one stateful streaming chunk step (`phoneme_chunk`: window including lookahead;
    /// `voice_vec`: 224-float external speaker embedding; `commit_len`: committed token count).
    pub fn step(
        &mut self,
        phoneme_chunk: &[u32],
        voice_vec: &[f32],
        commit_len: usize,
    ) -> Result<Vec<f32>, &'static str> {
        if phoneme_chunk.is_empty() {
            return Err("step: phoneme_chunk is empty");
        }
        if commit_len == 0 || commit_len > phoneme_chunk.len() {
            return Err("step: commit_len out of bounds");
        }
        if voice_vec.len() != VOICE_DIM {
            return Err("step: voice_vec must have length 224");
        }

        let enc_spk = &voice_vec[..ENC_DIM];
        let dec_spk = &voice_vec[ENC_DIM..];
        let chunk_len = phoneme_chunk.len();

        // 1. Phoneme embedding + encoder speaker vector -> 4-loop streaming encoder.
        let mut x_enc = vec![0.0f32; chunk_len * ENC_DIM];
        for (ti, &tok) in phoneme_chunk.iter().enumerate() {
            let id = (tok as usize).min(PAD_ID);
            let src = &self.w.emb[id * ENC_DIM..(id + 1) * ENC_DIM];
            let dst = &mut x_enc[ti * ENC_DIM..(ti + 1) * ENC_DIM];
            for c in 0..ENC_DIM {
                dst[c] = src[c] + enc_spk[c];
            }
        }

        run_looped_block_step(
            &self.w.encoder,
            &self.w.enc_inv_freq,
            ENC_DIM,
            ENC_HEADS,
            ENC_LOOPS,
            ENC_WINDOW,
            ENC_LOOKAHEAD,
            &mut x_enc,
            chunk_len,
            &mut self.st.enc_kv,
            &mut self.st.enc_pos,
            commit_len,
            None,
        );

        // 2. Duration head -> integer 80 Hz frame counts.
        let mut durs = Vec::with_capacity(chunk_len);
        let mut ends = Vec::with_capacity(chunk_len);
        let mut t_all = 0usize;
        let mut dur_hid = [0.0f32; 32];
        for ti in 0..chunk_len {
            let h = &x_enc[ti * ENC_DIM..(ti + 1) * ENC_DIM];
            linear_vec(h, ENC_DIM, &self.w.dur0_w, 32, &self.w.dur0_b, &mut dur_hid);
            for v in &mut dur_hid {
                *v = silu(*v);
            }
            let log_dur = dot_f32(&self.w.dur1_w, &dur_hid) + self.w.dur1_b;
            let d = exp_fast(log_dur.clamp(0.0, 4.5)).round_ties_even().max(1.0) as usize;
            durs.push(d);
            t_all += d;
            ends.push(t_all);
        }
        let t_commit = ends[commit_len - 1];

        // 3. Decoder speaker bias & per-loop FiLM `[DEC_LOOPS, 2, DEC_DIM]`.
        let mut dec_spk_bias = [0.0f32; DEC_DIM];
        linear_vec(
            dec_spk,
            DEC_SPK_DIM,
            &self.w.dec_spk_w,
            DEC_DIM,
            &self.w.dec_spk_b,
            &mut dec_spk_bias,
        );
        let mut film_hid = [0.0f32; FILM_HIDDEN];
        linear_vec(
            dec_spk,
            DEC_SPK_DIM,
            &self.w.dec_film0_w,
            FILM_HIDDEN,
            &self.w.dec_film0_b,
            &mut film_hid,
        );
        for v in &mut film_hid {
            *v = silu(*v);
        }
        let mut dec_film = vec![0.0f32; DEC_LOOPS * 2 * DEC_DIM];
        linear_vec(
            &film_hid,
            FILM_HIDDEN,
            &self.w.dec_film1_w,
            DEC_LOOPS * 2 * DEC_DIM,
            &self.w.dec_film1_b,
            &mut dec_film,
        );

        // Expand encoder states + 6 positional features -> batch `dec_in`.
        let dec_in_dim = ENC_DIM + N_POS_FEAT;
        let mut dec_in_all = vec![0.0f32; t_all * dec_in_dim];
        let mut f_idx = 0usize;
        for (pi, &d) in durs.iter().enumerate() {
            let enc_row = &x_enc[pi * ENC_DIM..(pi + 1) * ENC_DIM];
            let dur_f = d as f32;
            let log_d = ln_fast(dur_f);
            let inv_dm1 = if d > 1 { 1.0 / (dur_f - 1.0) } else { 0.0 };
            for j in 0..d {
                let jf = j as f32;
                let frac = if d > 1 { jf * inv_dm1 } else { 0.5 };
                let pos_start = jf.min(10.0) * 0.1;
                let pos_end = (dur_f - 1.0 - jf).min(10.0) * 0.1;
                let t_abs = (f_idx as f32) + (self.st.dec_pos as f32);
                let stream_pos = tanh_fast(t_abs / 300.0);

                let dst = &mut dec_in_all[f_idx * dec_in_dim..(f_idx + 1) * dec_in_dim];
                dst[..ENC_DIM].copy_from_slice(enc_row);
                dst[ENC_DIM] = frac;
                dst[ENC_DIM + 1] = frac * frac;
                dst[ENC_DIM + 2] = pos_start;
                dst[ENC_DIM + 3] = pos_end;
                dst[ENC_DIM + 4] = log_d;
                dst[ENC_DIM + 5] = stream_pos;
                f_idx += 1;
            }
        }
        let mut dec_in_bias = [0.0f32; DEC_DIM];
        for c in 0..DEC_DIM {
            dec_in_bias[c] = self.w.dec_in_b[c] + dec_spk_bias[c];
        }
        let mut h_dec = vec![0.0f32; t_all * DEC_DIM];
        linear_batch(
            &dec_in_all,
            dec_in_dim,
            t_all,
            dec_in_dim,
            &self.w.dec_in_w,
            DEC_DIM,
            &dec_in_bias,
            &mut h_dec,
            false,
        );

        // 4. 4-loop streaming frame decoder.
        run_looped_block_step(
            &self.w.decoder,
            &self.w.dec_inv_freq,
            DEC_DIM,
            DEC_HEADS,
            DEC_LOOPS,
            DEC_WINDOW,
            DEC_LOOKAHEAD,
            &mut h_dec,
            t_all,
            &mut self.st.dec_kv,
            &mut self.st.dec_pos,
            t_commit,
            Some(&dec_film),
        );

        // 5. Batch `out_head` for `need_frames = min(t_commit + 1, t_all)`.
        let need_frames = (t_commit + 1).min(t_all);
        let mut raw_all = vec![0.0f32; need_frames * VOC_IN_DIM];
        linear_batch(
            &h_dec,
            DEC_DIM,
            need_frames,
            DEC_DIM,
            &self.w.out_head_w,
            VOC_IN_DIM,
            &self.w.out_head_b,
            &mut raw_all,
            false,
        );

        let mut lf0 = vec![0.0f32; t_commit];
        let mut voi = vec![0.0f32; t_commit];
        let mut mcep = vec![0.0f32; t_commit * N_MCEP];
        let mut bap = vec![0.0f32; t_commit * N_BAP];

        let mut s_cat = vec![0.0f32; (STEM_PAD_LEFT + t_commit + 1) * VOC_IN_DIM];
        s_cat[..STEM_PAD_LEFT * VOC_IN_DIM].copy_from_slice(&self.st.stem_buf);

        for t in 0..need_frames {
            let raw_out = &raw_all[t * VOC_IN_DIM..(t + 1) * VOC_IN_DIM];
            let lf0_v = (raw_out[0] * self.w.lf0_std + self.w.lf0_mean).clamp(3.85, 6.2);
            let voi_v = sigmoid(raw_out[1]).clamp(0.0, 1.0);
            let dst_feat =
                &mut s_cat[(STEM_PAD_LEFT + t) * VOC_IN_DIM..(STEM_PAD_LEFT + t + 1) * VOC_IN_DIM];
            dst_feat[0] = (lf0_v - 5.2) * 2.5;
            dst_feat[1] = voi_v;

            for m in 0..N_MCEP {
                let mv = raw_out[2 + m] * self.w.mcep_std[m] + self.w.mcep_mean[m];
                dst_feat[2 + m] = mv * 0.25;
                if t < t_commit {
                    mcep[t * N_MCEP + m] = mv;
                }
            }
            for b in 0..N_BAP {
                let bv = 0.03 + 0.97 * sigmoid(raw_out[2 + N_MCEP + b]);
                dst_feat[2 + N_MCEP + b] = bv;
                if t < t_commit {
                    bap[t * N_BAP + b] = bv;
                }
            }
            let lat_off = 2 + N_MCEP + N_BAP;
            dst_feat[lat_off..lat_off + N_LATENT]
                .copy_from_slice(&raw_out[lat_off..lat_off + N_LATENT]);
            dst_feat[VOC_IN_DIM - 1] = raw_out[VOC_IN_DIM - 1];

            if t < t_commit {
                lf0[t] = lf0_v;
                voi[t] = voi_v;
            }
        }

        let new_stem_start = t_commit * VOC_IN_DIM;
        self.st
            .stem_buf
            .copy_from_slice(&s_cat[new_stem_start..new_stem_start + STEM_PAD_LEFT * VOC_IN_DIM]);

        Ok(self.run_vocoder_stream(t_commit, &s_cat, &lf0, &voi, &mcep, &bap, dec_spk))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn run_vocoder_stream(
        &mut self,
        t_syn: usize,
        s_cat: &[f32],
        lf0: &[f32],
        voi: &[f32],
        mcep: &[f32],
        bap: &[f32],
        dec_spk: &[f32],
    ) -> Vec<f32> {
        // 1. Batch zero-copy unfolded Stem Conv1d(88->120, k=5) + ChannelNorm1d.
        let mut h = vec![0.0f32; t_syn * VOC_DIM];
        linear_batch(
            s_cat,
            VOC_IN_DIM,
            t_syn,
            5 * VOC_IN_DIM,
            &self.w.stem_w,
            VOC_DIM,
            &self.w.stem_b,
            &mut h,
            false,
        );
        for t in 0..t_syn {
            layer_norm_inplace(
                &mut h[t * VOC_DIM..(t + 1) * VOC_DIM],
                &self.w.stem_norm.w,
                &self.w.stem_norm.b,
                LN_EPS,
            );
        }

        // 2. Vocoder FiLM `[4, 2, VOC_DIM]`.
        let mut vfilm_hid = [0.0f32; FILM_HIDDEN];
        linear_vec(
            dec_spk,
            DEC_SPK_DIM,
            &self.w.voc_film0_w,
            FILM_HIDDEN,
            &self.w.voc_film0_b,
            &mut vfilm_hid,
        );
        for v in &mut vfilm_hid {
            *v = silu(*v);
        }
        let mut voc_film = vec![0.0f32; 4 * 2 * VOC_DIM];
        linear_vec(
            &vfilm_hid,
            FILM_HIDDEN,
            &self.w.voc_film1_w,
            4 * 2 * VOC_DIM,
            &self.w.voc_film1_b,
            &mut voc_film,
        );

        // 3. 4 CausalConvNeXt1dBlockFiLM blocks with batch `pw1` and `pw2`.
        let mut x_cat = Vec::with_capacity((48 + t_syn) * VOC_DIM);
        let mut dw_all = vec![0.0f32; t_syn * VOC_DIM];
        let mut mid_all = vec![0.0f32; t_syn * VOC_MID_DIM];
        let mut buf_off = 0usize;

        for bi in 0..4 {
            let blk = &self.w.blocks[bi];
            let dil = BLK_DILATIONS[bi];
            let pad_l = BLK_PADS[bi];
            let sc = &voc_film[(bi * 2) * VOC_DIM..(bi * 2 + 1) * VOC_DIM];
            let sh = &voc_film[(bi * 2 + 1) * VOC_DIM..(bi * 2 + 2) * VOC_DIM];

            x_cat.clear();
            x_cat.extend_from_slice(
                &self.st.conv_buf[buf_off * VOC_DIM..(buf_off + pad_l) * VOC_DIM],
            );
            x_cat.extend_from_slice(&h);

            let new_buf_start = t_syn * VOC_DIM;
            self.st.conv_buf[buf_off * VOC_DIM..(buf_off + pad_l) * VOC_DIM]
                .copy_from_slice(&x_cat[new_buf_start..new_buf_start + pad_l * VOC_DIM]);
            buf_off += pad_l;

            for t in 0..t_syn {
                let dst = &mut dw_all[t * VOC_DIM..(t + 1) * VOC_DIM];
                dst.copy_from_slice(&blk.dw_b);
                for k in 0..7 {
                    let src = &x_cat[(t + k * dil) * VOC_DIM..(t + k * dil + 1) * VOC_DIM];
                    let kw = &blk.dw_w[k * VOC_DIM..(k + 1) * VOC_DIM];
                    fma_slice(dst, src, kw);
                }
                layer_norm_inplace(dst, &blk.norm.w, &blk.norm.b, LN_EPS);
                for c in 0..VOC_DIM {
                    dst[c] = dst[c] * (1.0 + sc[c]) + sh[c];
                }
            }

            linear_batch(
                &dw_all,
                VOC_DIM,
                t_syn,
                VOC_DIM,
                &blk.pw1_w,
                VOC_MID_DIM,
                &blk.pw1_b,
                &mut mid_all,
                false,
            );
            for v in &mut mid_all {
                *v = silu(*v);
            }
            linear_batch(
                &mid_all,
                VOC_MID_DIM,
                t_syn,
                VOC_MID_DIM,
                &blk.pw2_w,
                VOC_DIM,
                &blk.pw2_b,
                &mut h,
                true,
            );
        }

        // 4. Out norm + batch `head0` + GELU + batch `head2`.
        for t in 0..t_syn {
            layer_norm_inplace(
                &mut h[t * VOC_DIM..(t + 1) * VOC_DIM],
                &self.w.out_norm.w,
                &self.w.out_norm.b,
                LN_EPS,
            );
        }
        let mut h48_all = vec![0.0f32; t_syn * VOC_HEAD_MID];
        linear_batch(
            &h,
            VOC_DIM,
            t_syn,
            VOC_DIM,
            &self.w.head0_w,
            VOC_HEAD_MID,
            &self.w.head0_b,
            &mut h48_all,
            false,
        );
        for v in &mut h48_all {
            *v = gelu_exact(*v);
        }
        let mut head2_all = vec![0.0f32; t_syn * 3 * N_BINS];
        linear_batch(
            &h48_all,
            VOC_HEAD_MID,
            t_syn,
            VOC_HEAD_MID,
            &self.w.head2_w,
            3 * N_BINS,
            &self.w.head2_b,
            &mut head2_all,
            false,
        );

        // 5. DSP harmonic + noise synthesis + 512-pt RFFT/IRFFT + continuous overlap-add.
        let mut audio = vec![0.0f32; t_syn * HOP_80HZ];
        let mut h_frame = [0.0f32; N_FFT];
        let mut xh_re = [0.0f32; N_BINS];
        let mut xh_im = [0.0f32; N_BINS];
        let mut mcep_proj = [0.0f32; 2 * N_BINS];
        let mut aper = [0.0f32; N_BINS];
        let mut y_re = [0.0f32; N_BINS];
        let mut y_im = [0.0f32; N_BINS];
        let mut y_frame = [0.0f32; N_FFT];

        let mut phase = self.st.phase_state;
        let mut prev_tail = self.st.ola_tail;

        for t in 0..t_syn {
            let h_t = &h[t * VOC_DIM..(t + 1) * VOC_DIM];
            let h48 = &h48_all[t * VOC_HEAD_MID..(t + 1) * VOC_HEAD_MID];
            let head2_out = &head2_all[t * 3 * N_BINS..(t + 1) * 3 * N_BINS];
            let raw_r = dot_f32(&self.w.tilt_w, h_t) + self.w.tilt_b;
            let creak_logit = dot_f32(&self.w.creak_w, h48) + self.w.creak_b;

            let f0_s = exp_fast(lf0[t].clamp(3.85, 6.2));
            let v_c = voi[t].clamp(0.0, 1.0);
            let p_start = phase - TAU * (phase / TAU).floor();
            let dphi_raw = (TAU / FS) * f0_s * (HOP_80HZ as f32);
            let dphi = dphi_raw - TAU * (dphi_raw / TAU).floor();
            phase = p_start + dphi;

            // Band-limited closed-form glottal pulse via segmented rotation recurrence
            // (re-anchored every 64 samples -> < 1e-6 error with 64x fewer trig calls).
            let omega = (TAU / FS) * f0_s;
            let k_nyq = ((0.45 * FS) / f0_s).floor().max(1.0);
            let kp1 = k_nyq + 1.0;
            let r = 0.55 + 0.435 * sigmoid(raw_r + 1.5);
            let r2 = r * r;
            let rk = powi_fast(r, k_nyq as u32);
            let rms = (0.5 * r2 * (1.0 - rk * rk) / (1.0 - r2) + 1e-8).sqrt();
            let v_over_rms = v_c / rms;
            let rk_r = rk * r;
            let rk_r2 = rk * r2;

            let (sw1, cw1) = sin_cos_fast(omega);
            let (swk, cwk) = sin_cos_fast(k_nyq * omega);
            let (swp, cwp) = sin_cos_fast(kp1 * omega);

            for blk_start in (0..N_FFT).step_by(64) {
                let th0 = p_start + omega * (blk_start as f32);
                let (mut s1, mut c1) = sin_cos_fast(th0);
                let (mut sk, mut ck) = sin_cos_fast(k_nyq * th0);
                let (mut sp, mut cp) = sin_cos_fast(kp1 * th0);
                for j in 0..64 {
                    let n = blk_start + j;
                    let num = r * c1 - r2 - rk_r * cp + rk_r2 * ck;
                    let denom = 1.0 - 2.0 * r * c1 + r2;
                    h_frame[n] = (num / denom) * v_over_rms * self.w.w_sqrt[n];

                    let nc1 = c1 * cw1 - s1 * sw1;
                    s1 = s1 * cw1 + c1 * sw1;
                    c1 = nc1;

                    let nck = ck * cwk - sk * swk;
                    sk = sk * cwk + ck * swk;
                    ck = nck;

                    let ncp = cp * cwp - sp * swp;
                    sp = sp * cwp + cp * swp;
                    cp = ncp;
                }
            }

            self.w.fft.rfft(&h_frame, &mut xh_re, &mut xh_im);

            let base_idx = (self.st.noise_pos + t as u64) * 7;
            let n_idx = (base_idx % NOISE_FRAMES as u64) as usize;
            let c_idx = (base_idx % self.w.creak_frames as u64) as usize;
            let xn_re = &self.w.noise_re[n_idx * N_BINS..(n_idx + 1) * N_BINS];
            let xn_im = &self.w.noise_im[n_idx * N_BINS..(n_idx + 1) * N_BINS];
            let creak_g = 0.15 * sigmoid(creak_logit) * v_c;
            if creak_g > 0.0 {
                let cr_re = &self.w.creak_re[c_idx * N_BINS..(c_idx + 1) * N_BINS];
                let cr_im = &self.w.creak_im[c_idx * N_BINS..(c_idx + 1) * N_BINS];
                axpy_f32(&mut xh_re, cr_re, creak_g);
                axpy_f32(&mut xh_im, cr_im, creak_g);
            }

            mcep_proj.fill(0.0);
            let m_row = &mcep[t * N_MCEP..(t + 1) * N_MCEP];
            for m in 0..N_MCEP {
                let basis = &self.w.phi_fused[m * (2 * N_BINS)..(m + 1) * (2 * N_BINS)];
                axpy_f32(&mut mcep_proj, basis, m_row[m]);
            }
            let gate = sigmoid((m_row[0] - SILENCE_GATE_THRESH) * SILENCE_GATE_SLOPE);

            aper.fill(0.0);
            let b_row = &bap[t * N_BAP..(t + 1) * N_BAP];
            for b in 0..N_BAP {
                let brow = &self.w.bap_mat[b * N_BINS..(b + 1) * N_BINS];
                axpy_f32(&mut aper, brow, b_row[b]);
            }

            let g_re_d = &head2_out[..N_BINS];
            let g_im_d = &head2_out[N_BINS..2 * N_BINS];
            let log_n_d = &head2_out[2 * N_BINS..];
            let mp_scale = self.w.min_phase_scale;

            for k in 0..N_BINS {
                let env_mag = exp_fast(mcep_proj[k].clamp(-12.0, 6.0)) * gate;
                let phi_min = mcep_proj[N_BINS + k] * mp_scale;
                let gr0 = env_mag * (1.0 + g_re_d[k]);
                let gi0 = env_mag * g_im_d[k];
                let (sp, cp) = sin_cos_fast(phi_min);
                let g_re = gr0 * cp - gi0 * sp;
                let g_im = gr0 * sp + gi0 * cp;

                let ap = aper[k].clamp(0.03, 1.0);
                let n_mag =
                    env_mag * (1.0 - v_c * (1.0 - ap)) * exp_fast(log_n_d[k].clamp(-4.0, 3.0));

                y_re[k] = xh_re[k] * g_re - xh_im[k] * g_im + xn_re[k] * n_mag;
                y_im[k] = xh_re[k] * g_im + xh_im[k] * g_re + xn_im[k] * n_mag;
            }

            self.w.fft.irfft(&y_re, &y_im, &mut y_frame);
            for n in 0..N_FFT {
                y_frame[n] *= self.w.w_sqrt[n];
            }

            let out_slice = &mut audio[t * HOP_80HZ..(t + 1) * HOP_80HZ];
            for n in 0..OLA_TAIL {
                out_slice[n] = (y_frame[n] + prev_tail[n]).clamp(-0.99, 0.99);
            }
            for n in OLA_TAIL..HOP_80HZ {
                out_slice[n] = y_frame[n].clamp(-0.99, 0.99);
            }
            prev_tail.copy_from_slice(&y_frame[HOP_80HZ..N_FFT]);
        }

        self.st.phase_state = phase - TAU * (phase / TAU).floor();
        self.st.ola_tail = prev_tail;
        self.st.noise_pos += t_syn as u64;
        audio
    }
}

/// Exact streaming step for `LoopedXSASWABlock` (encoder or decoder) with batch SIMD GEMM.
#[allow(clippy::too_many_arguments)]
fn run_looped_block_step(
    blk: &LoopedBlockWeights,
    inv_freq: &[f32],
    dim: usize,
    heads: usize,
    loops: usize,
    window: usize,
    lookahead: usize,
    h: &mut [f32],
    chunk_len: usize,
    kv_cache: &mut [f32],
    pos_offset: &mut i64,
    commit_len: usize,
    film: Option<&[f32]>,
) {
    let head_dim = dim / heads;
    let half_hd = head_dim / 2;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let pos_off = *pos_offset;
    let hidden = 2 * dim;

    let mut cos_tab = vec![0.0f32; chunk_len * half_hd];
    let mut sin_tab = vec![0.0f32; chunk_len * half_hd];
    for t in 0..chunk_len {
        let p = (pos_off + t as i64) as f32;
        for i in 0..half_hd {
            let (s, c) = sin_cos_fast(p * inv_freq[i]);
            cos_tab[t * half_hd + i] = c;
            sin_tab[t * half_hd + i] = s;
        }
    }

    let kv_len = NUM_SINKS + window + chunk_len;
    let mut h_in_all = vec![0.0f32; chunk_len * dim];
    let mut qkv_all = vec![0.0f32; chunk_len * 3 * dim];
    let mut q_buf = vec![0.0f32; heads * chunk_len * head_dim];
    let mut k_buf = vec![0.0f32; heads * chunk_len * head_dim];
    let mut v_buf = vec![0.0f32; heads * chunk_len * head_dim];
    let mut scores = vec![0.0f32; kv_len];
    let mut y_head = vec![0.0f32; head_dim];
    let mut z_all = vec![0.0f32; chunk_len * dim];
    let mut gu_all = vec![0.0f32; chunk_len * 4 * dim];
    let mut swiglu_all = vec![0.0f32; chunk_len * hidden];

    let cache_layer_stride = 2 * heads * window * head_dim;
    let cache_kv_stride = heads * window * head_dim;
    let cache_head_stride = window * head_dim;
    let sink_layer_stride = heads * NUM_SINKS * head_dim;

    for loop_idx in 0..loops {
        let loop_emb = &blk.loop_emb[loop_idx * dim..(loop_idx + 1) * dim];
        let film_sc = film.map(|f| &f[(loop_idx * 2) * dim..(loop_idx * 2 + 1) * dim]);
        let film_sh = film.map(|f| &f[(loop_idx * 2 + 1) * dim..(loop_idx * 2 + 2) * dim]);

        // 1. Pre-norm + loop embedding + FiLM -> batch QKV GEMM -> RoPE.
        for t in 0..chunk_len {
            let h_t = &h[t * dim..(t + 1) * dim];
            let dst = &mut h_in_all[t * dim..(t + 1) * dim];
            for c in 0..dim {
                dst[c] = h_t[c] + loop_emb[c];
            }
            layer_norm_inplace(dst, &blk.norm1.w, &blk.norm1.b, LN_EPS);
            if let (Some(sc), Some(sh)) = (film_sc, film_sh) {
                for c in 0..dim {
                    dst[c] = dst[c] * (1.0 + sc[c]) + sh[c];
                }
            }
        }
        linear_batch(
            &h_in_all,
            dim,
            chunk_len,
            dim,
            &blk.qkv_w,
            3 * dim,
            &blk.qkv_b,
            &mut qkv_all,
            false,
        );

        for t in 0..chunk_len {
            let qkv_row = &qkv_all[t * 3 * dim..(t + 1) * 3 * dim];
            let cos_t = &cos_tab[t * half_hd..(t + 1) * half_hd];
            let sin_t = &sin_tab[t * half_hd..(t + 1) * half_hd];
            for hd in 0..heads {
                let q_src = &qkv_row[hd * head_dim..(hd + 1) * head_dim];
                let k_src = &qkv_row[dim + hd * head_dim..dim + (hd + 1) * head_dim];
                let v_src = &qkv_row[2 * dim + hd * head_dim..2 * dim + (hd + 1) * head_dim];
                let dst_off = (hd * chunk_len + t) * head_dim;
                for i in 0..half_hd {
                    let c = cos_t[i];
                    let s = sin_t[i];
                    let q1 = q_src[i];
                    let q2 = q_src[i + half_hd];
                    q_buf[dst_off + i] = q1 * c - q2 * s;
                    q_buf[dst_off + i + half_hd] = q1 * s + q2 * c;

                    let k1 = k_src[i];
                    let k2 = k_src[i + half_hd];
                    k_buf[dst_off + i] = k1 * c - k2 * s;
                    k_buf[dst_off + i + half_hd] = k1 * s + k2 * c;
                }
                v_buf[dst_off..dst_off + head_dim].copy_from_slice(v_src);
            }
        }

        // 2. Sliding-window + 2-sink attention + XSA projection.
        let layer_base = loop_idx * cache_layer_stride;
        for hd in 0..heads {
            let sk_base = loop_idx * sink_layer_stride + hd * NUM_SINKS * head_dim;
            let kc_base = layer_base + hd * cache_head_stride;
            let vc_base = layer_base + cache_kv_stride + hd * cache_head_stride;

            for t in 0..chunk_len {
                let q_pos = pos_off + t as i64;
                let min_pos = q_pos - (window as i64) + 1;
                let max_pos = q_pos + (lookahead as i64);
                let q_vec =
                    &q_buf[(hd * chunk_len + t) * head_dim..(hd * chunk_len + t + 1) * head_dim];

                let mut max_s = f32::NEG_INFINITY;
                for s_i in 0..NUM_SINKS {
                    let k_s = &blk.sink_k[sk_base + s_i * head_dim..sk_base + (s_i + 1) * head_dim];
                    let sc = dot_f32(q_vec, k_s) * scale;
                    scores[s_i] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                for j in 0..window {
                    let kp = pos_off - (window as i64) + j as i64;
                    let idx = NUM_SINKS + j;
                    if kp >= 0 && kp >= min_pos && kp <= max_pos {
                        let k_c = &kv_cache[kc_base + j * head_dim..kc_base + (j + 1) * head_dim];
                        let sc = dot_f32(q_vec, k_c) * scale;
                        scores[idx] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    } else {
                        scores[idx] = -1e9;
                    }
                }
                for j in 0..chunk_len {
                    let kp = pos_off + j as i64;
                    let idx = NUM_SINKS + window + j;
                    if kp >= min_pos && kp <= max_pos {
                        let k_n = &k_buf
                            [(hd * chunk_len + j) * head_dim..(hd * chunk_len + j + 1) * head_dim];
                        let sc = dot_f32(q_vec, k_n) * scale;
                        scores[idx] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    } else {
                        scores[idx] = -1e9;
                    }
                }

                let mut sum_exp = 0.0f32;
                for sc in &mut scores {
                    if *sc <= -1e8 {
                        *sc = 0.0;
                    } else {
                        let e = exp_fast(*sc - max_s);
                        *sc = e;
                        sum_exp += e;
                    }
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

                y_head.fill(0.0);
                for s_i in 0..NUM_SINKS {
                    let w_a = scores[s_i] * inv_sum;
                    if w_a > 0.0 {
                        let v_s =
                            &blk.sink_v[sk_base + s_i * head_dim..sk_base + (s_i + 1) * head_dim];
                        axpy_f32(&mut y_head, v_s, w_a);
                    }
                }
                for j in 0..window {
                    let w_a = scores[NUM_SINKS + j] * inv_sum;
                    if w_a > 0.0 {
                        let v_c = &kv_cache[vc_base + j * head_dim..vc_base + (j + 1) * head_dim];
                        axpy_f32(&mut y_head, v_c, w_a);
                    }
                }
                for j in 0..chunk_len {
                    let w_a = scores[NUM_SINKS + window + j] * inv_sum;
                    if w_a > 0.0 {
                        let v_n = &v_buf
                            [(hd * chunk_len + j) * head_dim..(hd * chunk_len + j + 1) * head_dim];
                        axpy_f32(&mut y_head, v_n, w_a);
                    }
                }

                let v_self =
                    &v_buf[(hd * chunk_len + t) * head_dim..(hd * chunk_len + t + 1) * head_dim];
                let v_norm = dot_f32(v_self, v_self).sqrt() + 1e-6;
                let coef = dot_f32(&y_head, v_self) / (v_norm * v_norm);
                let z_dst = &mut z_all[t * dim + hd * head_dim..t * dim + (hd + 1) * head_dim];
                for i in 0..head_dim {
                    z_dst[i] = y_head[i] - coef * v_self[i];
                }
            }
        }

        // 3. Batch output projection residual + LayerNorm + batch SwiGLU FFN residual.
        linear_batch(
            &z_all, dim, chunk_len, dim, &blk.out_w, dim, &blk.out_b, h, true,
        );
        h_in_all.copy_from_slice(h);
        for t in 0..chunk_len {
            layer_norm_inplace(
                &mut h_in_all[t * dim..(t + 1) * dim],
                &blk.norm2.w,
                &blk.norm2.b,
                LN_EPS,
            );
        }
        linear_batch(
            &h_in_all,
            dim,
            chunk_len,
            dim,
            &blk.ffn_gu_w,
            4 * dim,
            &blk.ffn_gu_b,
            &mut gu_all,
            false,
        );
        for t in 0..chunk_len {
            let gu = &gu_all[t * 4 * dim..(t + 1) * 4 * dim];
            let sw = &mut swiglu_all[t * hidden..(t + 1) * hidden];
            for i in 0..hidden {
                sw[i] = silu(gu[i]) * gu[hidden + i];
            }
        }
        linear_batch(
            &swiglu_all,
            hidden,
            chunk_len,
            hidden,
            &blk.ffn_dn_w,
            dim,
            &blk.ffn_dn_b,
            h,
            true,
        );

        // 4. Update sliding KV cache for committed slice `0..commit_len`.
        for hd in 0..heads {
            let kc_base = layer_base + hd * cache_head_stride;
            let vc_base = layer_base + cache_kv_stride + hd * cache_head_stride;
            let kb_base = hd * chunk_len * head_dim;
            if commit_len >= window {
                let src_start = (commit_len - window) * head_dim;
                kv_cache[kc_base..kc_base + cache_head_stride].copy_from_slice(
                    &k_buf[kb_base + src_start..kb_base + src_start + cache_head_stride],
                );
                kv_cache[vc_base..vc_base + cache_head_stride].copy_from_slice(
                    &v_buf[kb_base + src_start..kb_base + src_start + cache_head_stride],
                );
            } else {
                let shift = commit_len * head_dim;
                let keep = (window - commit_len) * head_dim;
                kv_cache.copy_within(kc_base + shift..kc_base + cache_head_stride, kc_base);
                kv_cache[kc_base + keep..kc_base + cache_head_stride]
                    .copy_from_slice(&k_buf[kb_base..kb_base + shift]);
                kv_cache.copy_within(vc_base + shift..vc_base + cache_head_stride, vc_base);
                kv_cache[vc_base + keep..vc_base + cache_head_stride]
                    .copy_from_slice(&v_buf[kb_base..kb_base + shift]);
            }
        }
    }

    *pos_offset += commit_len as i64;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_bytes_rejects_bad_magic_and_truncated_blob() {
        assert!(ChotuStreamEngine::from_bytes(b"NOPE").is_err());
        assert!(ChotuStreamEngine::from_bytes(b"CTTS\x01\x00\x00\x00\x00\x00\x00\x00").is_err());
    }
}
