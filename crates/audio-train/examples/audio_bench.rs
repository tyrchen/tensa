//! Symmetric GPU audio training benchmark for `tensa-ops` + `tensa-audio-train`
//! (Metal 4 NAX / Metal 3 simdgroup / CUDA Tensor Core), paired with
//! `benchmarks/audio_vs_pytorch.py`.
//!
//! Run with:
//! ```bash
//! cargo run --release -p tensa-audio-train --example audio_bench -- --out benchmarks/results/tensa_audio_raw.json
//! ```
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::print_stderr, clippy::disallowed_methods)]

#[cfg(any(target_os = "macos", feature = "cuda"))]
mod gpu_bench {
    use std::{error::Error, path::PathBuf, time::Instant};

    use serde::Serialize;
    use tensa_audio_train::{
        CombinedDisc, DefaultAudioBackend, GpuMultiResSpecLoss, default_audio_device,
    };
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
    use tensa_ops::TrainBackend;

    type AnyResult<T> = std::result::Result<T, Box<dyn Error>>;

    #[derive(Debug, Serialize)]
    struct CaseResult {
        name: String,
        variant: String,
        shape: String,
        warmup: usize,
        iters: usize,
        mean_ms: f64,
        p50_ms: f64,
        min_ms: f64,
        tflops: Option<f64>,
        effective_gb_s: Option<f64>,
    }

    #[derive(Debug, Serialize)]
    struct BenchReport {
        backend: String,
        nax_active: bool,
        cases: Vec<CaseResult>,
    }

    fn fill_det(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let u = ((s >> 33) as f32) / (u32::MAX as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn upload(
        dev: &DefaultAudioBackend,
        data: &[f32],
    ) -> AnyResult<<DefaultAudioBackend as Backend>::Buffer> {
        Ok(dev.device_buffer_from_slice(data)?)
    }

    fn alloc_zeros(
        dev: &DefaultAudioBackend,
        len: usize,
    ) -> AnyResult<<DefaultAudioBackend as Backend>::Buffer> {
        Ok(dev.alloc_zeroed_buffer(len.max(1) * std::mem::size_of::<f32>(), Placement::Device)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn time_case<F: FnMut() -> AnyResult<()>>(
        name: &str,
        variant: &str,
        shape: &str,
        warmup: usize,
        iters: usize,
        flops: Option<f64>,
        bytes: Option<f64>,
        mut f: F,
    ) -> AnyResult<CaseResult> {
        for _ in 0..warmup {
            f()?;
        }
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            f()?;
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        let mean_ms = times.iter().sum::<f64>() / (times.len() as f64);
        let p50_ms = times[times.len() / 2];
        let min_ms = times[0];
        let tflops = flops.map(|fl| fl / (p50_ms * 1e-3) / 1e12);
        let effective_gb_s = bytes.map(|by| by / (p50_ms * 1e-3) / 1e9);
        Ok(CaseResult {
            name: name.to_string(),
            variant: variant.to_string(),
            shape: shape.to_string(),
            warmup,
            iters,
            mean_ms,
            p50_ms,
            min_ms,
            tflops,
            effective_gb_s,
        })
    }

    pub fn run() -> AnyResult<()> {
        let mut out_path: Option<PathBuf> = None;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if arg == "--out" {
                out_path = args.next().map(PathBuf::from);
            }
        }

        let dev_arc = default_audio_device()?;
        let dev: &DefaultAudioBackend = dev_arc.as_ref();
        let ops = dev_arc.load_audio_ops()?;
        let nax_active = ops.has_nax_gemm();
        let backend = if cfg!(target_os = "macos") {
            if nax_active {
                "metal4-nax"
            } else {
                "metal3-simdgroup"
            }
        } else {
            "cuda"
        };

        let mut cases = Vec::new();

        // 1. Audio GEMM NT (2048 x 512 x 512) & (4096 x 1024 x 1024): NAX vs simdgroup
        for &(m, k, n, reps, iters) in &[
            (2048usize, 512usize, 512usize, 8usize, 25usize),
            (4096, 1024, 1024, 4, 20),
        ] {
            let a = upload(dev, &fill_det(m * k, 11, 0.2))?;
            let b = upload(dev, &fill_det(n * k, 12, 0.2))?;
            let bias = upload(dev, &fill_det(n, 13, 0.1))?;
            let c = alloc_zeros(dev, m * n)?;
            let flops = 2.0 * (m as f64) * (k as f64) * (n as f64) * (reps as f64);
            let shape = format!("M={m},K={k},N={n},reps={reps}");
            let cname = format!("audio_gemm_nt_{m}x{k}x{n}");

            cases.push(time_case(
                &cname,
                "tensa_nax_auto",
                &shape,
                6,
                iters,
                Some(flops),
                None,
                || {
                    let mut enc = dev.begin_batch()?;
                    for _ in 0..reps {
                        ops.gemm_nt(
                            &mut enc,
                            a.view(),
                            b.view(),
                            bias.view(),
                            c.view(),
                            m,
                            k,
                            n,
                            false,
                            1.0,
                            0.0,
                        )?;
                    }
                    enc.commit_and_wait()?;
                    Ok(())
                },
            )?);
            cases.push(time_case(
                &cname,
                "tensa_simdgroup_32x32",
                &shape,
                6,
                iters,
                Some(flops),
                None,
                || {
                    let mut enc = dev.begin_batch()?;
                    for _ in 0..reps {
                        ops.gemm_nt_simdgroup(
                            &mut enc,
                            a.view(),
                            b.view(),
                            bias.view(),
                            c.view(),
                            m,
                            k,
                            n,
                            false,
                            1.0,
                            0.0,
                        )?;
                    }
                    enc.commit_and_wait()?;
                    Ok(())
                },
            )?);
        }

        // 2. AdaIN1d + LeakyReLU fwd+bwd (B=16, T=512, C=512): Fused vs Unfused
        {
            let (b, t, c) = (16usize, 512usize, 512usize);
            let elems = b * t * c;
            let x = upload(dev, &fill_det(elems, 21, 0.8))?;
            let gb = upload(dev, &fill_det(b * 2 * c, 22, 0.3))?;
            let dy = upload(dev, &fill_det(elems, 23, 0.5))?;
            let y = alloc_zeros(dev, elems)?;
            let y_mid = alloc_zeros(dev, elems)?;
            let dy_mid = alloc_zeros(dev, elems)?;
            let mean = alloc_zeros(dev, b * c)?;
            let rstd = alloc_zeros(dev, b * c)?;
            let dx = alloc_zeros(dev, elems)?;
            let dgb = alloc_zeros(dev, b * 2 * c)?;
            let fused_bytes = (5 * elems * 4) as f64;
            let shape = format!("B={b},T={t},C={c}");

            cases.push(time_case(
                "adain1d_leaky_relu_fwd_bwd",
                "tensa_fused",
                &shape,
                10,
                40,
                None,
                Some(fused_bytes),
                || {
                    let mut enc = dev.begin_batch()?;
                    ops.adain1d_leaky_relu_fwd(
                        &mut enc,
                        x.view(),
                        gb.view(),
                        y.view(),
                        mean.view(),
                        rstd.view(),
                        b,
                        t,
                        c,
                        true,
                        1e-5,
                        0.1,
                    )?;
                    ops.adain1d_leaky_relu_bwd(
                        &mut enc,
                        x.view(),
                        gb.view(),
                        mean.view(),
                        rstd.view(),
                        dy.view(),
                        dx.view(),
                        dgb.view(),
                        b,
                        t,
                        c,
                        true,
                        1e-5,
                        0.1,
                    )?;
                    enc.commit_and_wait()?;
                    Ok(())
                },
            )?);

            cases.push(time_case(
                "adain1d_leaky_relu_fwd_bwd",
                "tensa_unfused",
                &shape,
                10,
                40,
                None,
                Some(fused_bytes),
                || {
                    let mut enc = dev.begin_batch()?;
                    ops.adain1d_fwd(
                        &mut enc,
                        x.view(),
                        gb.view(),
                        y_mid.view(),
                        mean.view(),
                        rstd.view(),
                        b,
                        t,
                        c,
                        true,
                        1e-5,
                    )?;
                    ops.leaky_relu_fwd(&mut enc, y_mid.view(), y.view(), elems, 0.1)?;
                    ops.leaky_relu_bwd(
                        &mut enc,
                        y_mid.view(),
                        dy.view(),
                        dy_mid.view(),
                        elems,
                        0.1,
                    )?;
                    ops.adain1d_bwd(
                        &mut enc,
                        x.view(),
                        gb.view(),
                        mean.view(),
                        rstd.view(),
                        dy_mid.view(),
                        dx.view(),
                        dgb.view(),
                        b,
                        t,
                        c,
                        true,
                        1e-5,
                    )?;
                    enc.commit_and_wait()?;
                    Ok(())
                },
            )?);
        }

        // 3. 4-Scale Multi-Resolution STFT + Log-Mel Loss fwd+bwd (B=16, L=24000)
        {
            let (batch, wav_len) = (16usize, 24_000usize);
            let spec_loss = GpuMultiResSpecLoss::new(dev)?;
            let ws = spec_loss.alloc_workspace(dev, batch, wav_len)?;
            let pred = upload(dev, &fill_det(batch * wav_len, 31, 0.4))?;
            let gt = upload(dev, &fill_det(batch * wav_len, 32, 0.4))?;
            let shape = format!("B={batch},L={wav_len},scales=4");
            cases.push(time_case(
                "multires_stft_mel_loss_fwd_bwd",
                "tensa_gpu_zero_sync",
                &shape,
                6,
                25,
                None,
                None,
                || {
                    let mut enc = dev.begin_batch()?;
                    spec_loss.encode_loss_and_grad(
                        &mut enc,
                        &ops,
                        pred.view(),
                        gt.view(),
                        &ws,
                        1.0,
                    )?;
                    enc.commit_and_wait()?;
                    Ok(())
                },
            )?);
        }

        // 4. Full CombinedDisc (3 MRD + 5 MPD, c_mrd=32, c_mpd=32) D-step + G-step (B=8, L=12000)
        {
            let (batch, wav_len) = (8usize, 12_000usize);
            let disc = CombinedDisc::new(dev, 32, 32, 42)?.with_f16_acc(true);
            let real = upload(dev, &fill_det(batch * wav_len, 41, 0.4))?;
            let fake = upload(dev, &fill_det(batch * wav_len, 42, 0.4))?;
            let d_wav_fake = alloc_zeros(dev, batch * wav_len)?;
            let shape = format!("B={batch},L={wav_len},mrd=3,mpd=5");

            let ws_real = disc.alloc_workspace(dev, batch, wav_len)?;
            let ws_fake = disc.alloc_workspace(dev, batch, wav_len)?;
            cases.push(time_case(
                "combined_disc_d_g_step",
                "tensa_implicit_f16acc",
                &shape,
                4,
                15,
                None,
                None,
                || {
                    let mut enc = dev.begin_batch()?;
                    disc.encode_d_step(
                        &mut enc,
                        &ops,
                        real.view(),
                        fake.view(),
                        &ws_real,
                        &ws_fake,
                        false,
                    )?;
                    disc.encode_g_step(
                        &mut enc,
                        &ops,
                        real.view(),
                        fake.view(),
                        &ws_real,
                        &ws_fake,
                        d_wav_fake.view(),
                        1.0,
                        2.0,
                        0.0,
                        false,
                    )?;
                    enc.commit_and_wait()?;
                    Ok(())
                },
            )?);
        }

        let report = BenchReport {
            backend: backend.to_string(),
            nax_active,
            cases,
        };
        let json = serde_json::to_string_pretty(&report)?;
        if let Some(p) = out_path {
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&p, &json)?;
        }
        println!("{json}");
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    gpu_bench::run()?;
    #[cfg(not(any(target_os = "macos", feature = "cuda")))]
    eprintln!("audio_bench requires macOS Metal or `--features cuda`");
    Ok(())
}
