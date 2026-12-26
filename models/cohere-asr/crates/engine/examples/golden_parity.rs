//! Golden parity verification against PyTorch FP32 CPU reference outputs.
#![allow(
    clippy::print_stdout,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::unwrap_used
)]

use std::path::PathBuf;

use tensa_cohere_asr::{
    core::{decode_audio_file, extract_log_mel},
    engine::{
        EngineConfig, Language, MelConfig, Precision, TranscribeEngine, TranscribeOptions,
        TranscriptMode,
    },
};

fn read_npy_f32_2d(path: &std::path::Path, rows: usize, cols: usize) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read npy");
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let major = bytes[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([bytes[8], bytes[9]]) as usize
    } else {
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize
    };
    let header_start = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&bytes[header_start..header_start + header_len]).unwrap();
    let fortran = header.contains("'fortran_order': True");
    let data_start = header_start + header_len;
    let raw: Vec<f32> = bytes[data_start..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    if !fortran {
        return raw;
    }
    let mut row_major = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            row_major[r * cols + c] = raw[c * rows + r];
        }
    }
    row_major
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let golden_dir = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| {
        "/Users/tchen/.gemini/antigravity-cli/brain/cc98d493-e8cc-4dd7-bec5-38b673483cbc/scratch/\
         cohere-golden"
            .to_string()
    }));
    let model_dir = PathBuf::from(std::env::args().nth(2).unwrap_or_else(|| {
        "/Users/tchen/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano/\
         snapshots/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
            .to_string()
    }));

    let wav_path = golden_dir.join("sample_5s_16k.wav");
    let golden_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(golden_dir.join("golden.json"))?)?;

    // 1. Verify Log-Mel Spectrogram parity
    let samples = decode_audio_file(&wav_path)?;
    let mel = extract_log_mel(&samples, &MelConfig::default(), 0.0)?;
    let ref_mel = read_npy_f32_2d(
        &golden_dir.join("mel_f32.npy"),
        mel.total_frames,
        mel.num_mel_bins,
    );
    assert_eq!(
        mel.data.len(),
        ref_mel.len(),
        "mel len mismatch: rust={} vs ref={}",
        mel.data.len(),
        ref_mel.len()
    );
    let mut max_abs = 0.0_f32;
    let mut mean_abs = 0.0_f64;
    let mut max_idx = 0usize;
    for (i, (&a, &b)) in mel.data.iter().zip(ref_mel.iter()).enumerate() {
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
            max_idx = i;
        }
        mean_abs += f64::from(d);
    }
    mean_abs /= mel.data.len() as f64;
    println!(
        "[MEL] shape=({}, {}), valid={}, max_abs={:.6e} (at frame={}, bin={}), mean_abs={:.6e}",
        mel.total_frames,
        mel.num_mel_bins,
        mel.valid_frames,
        max_abs,
        max_idx / mel.num_mel_bins,
        max_idx % mel.num_mel_bins,
        mean_abs
    );

    let ref_text = golden_json["verbatim_text"].as_str().unwrap();
    let ref_chunks = golden_json["timestamps_verbatim"]["chunks"]
        .as_array()
        .unwrap();

    // 2. Test BF16, Q8, Q4 end-to-end
    for precision in [Precision::Bf16, Precision::Q8, Precision::Q4] {
        println!("\n=== Testing Nano {precision} ===");
        let cfg = EngineConfig::default()
            .with_model("nano")
            .with_precision(precision)
            .with_progress(false);
        let mut engine = TranscribeEngine::from_local(&model_dir, cfg)?;
        println!(
            "[LOAD {precision}] device={} load={:.1}ms residency={} MiB metallib={} KiB",
            engine.device_name(),
            engine.load_ms(),
            engine.residency_mib(),
            engine.aot_metallib_kb()
        );

        let mut opts = TranscribeOptions::default();
        opts.language = Language::Zh;
        opts.mode = TranscriptMode::Verbatim;
        opts.timestamps = true;

        let res = engine.transcribe_file(&wav_path, &opts)?;
        println!(
            "[TRANSCRIBE {precision}] text={:?} (exact_match={})",
            res.text,
            res.text == ref_text
        );
        println!(
            "[TIMINGS {precision}] frontend={:.2}ms enc={:.2}ms dec={:.2}ms align={:.2}ms \
             total={:.2}ms rtf={:.1}x ({:.1} tok/s)",
            res.metrics.frontend_ms,
            res.metrics.encoder_ms,
            res.metrics.decoder_ms,
            res.metrics.align_ms,
            res.metrics.total_ms,
            res.metrics.realtime_factor,
            res.metrics.decode_tokens_per_sec,
        );
        println!(
            "[WORDS {precision}] count={} (ref={})",
            res.words.len(),
            ref_chunks.len()
        );
        for (i, w) in res.words.iter().enumerate() {
            let ref_str = ref_chunks.get(i).map_or_else(
                || "-".to_string(),
                |c| {
                    format!(
                        "{:?} [{:.2}, {:.2}]",
                        c["text"].as_str().unwrap(),
                        c["timestamp"][0].as_f64().unwrap(),
                        c["timestamp"][1].as_f64().unwrap()
                    )
                },
            );
            println!(
                "  #{i:02} rust={:?} [{:.2}, {:.2}]  |  ref={ref_str}",
                w.text, w.start, w.end
            );
        }

        // Single-encode dual-decode
        let dual = engine.transcribe_dual_file(&wav_path, Language::Zh, true)?;
        println!(
            "[DUAL {precision}] verbatim={:?} clean={:?} fillers={} total={:.2}ms (enc={:.2}ms \
             dec={:.2}ms rtf={:.1}x)",
            dual.verbatim,
            dual.clean,
            dual.fillers.len(),
            dual.metrics.total_ms,
            dual.metrics.encoder_ms,
            dual.metrics.decoder_ms,
            dual.metrics.realtime_factor,
        );
    }

    Ok(())
}
