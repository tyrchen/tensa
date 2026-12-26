//! Golden parity & speed check comparing native Metal 4 Unlimited-SVG against PyTorch CPU
//! reference.
#![allow(
    clippy::print_stdout,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods
)]

use std::{path::Path, time::Instant};

use tensa_unlimited_svg::{
    engine::{EngineConfig, Precision, SvgEngine, TraceOptions, preprocess_file},
    metal_runtime::DeviceBuffer,
};

fn read_bf16_as_f32(buf: &tensa_unlimited_svg::metal_runtime::MetalBuffer) -> Vec<f32> {
    let bytes = buf.as_bytes().expect("shared buffer");
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::bf16::from_le_bytes(*c).to_f32())
        .collect()
}

fn stats(v: &[f32]) -> (f32, f32) {
    let mean = v.iter().copied().sum::<f32>() / v.len() as f32;
    let var = v.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / v.len() as f32;
    (mean, var.sqrt())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let img_path = args.get(1).map(String::as_str).unwrap_or(
        "/Users/tchen/projects/reshape-org/blackbox/videos/chime-01/assets/chime-icon.png",
    );
    let prec = args
        .get(2)
        .and_then(|s| Precision::parse_label(s))
        .unwrap_or(Precision::Bf16);
    let full = args.iter().any(|a| a == "--full");

    let mut engine = SvgEngine::from_local(EngineConfig::default().with_precision(prec))
        .expect("load local Unlimited-SVG");
    let diag = engine.diagnostics();
    println!("Diagnostics: {diag:#?}");

    let pre = preprocess_file(Path::new(img_path)).expect("preprocess image");
    println!("Preprocessed orig_size={:?}", pre.orig_size);

    let t0 = Instant::now();
    let (stages, logits0, ids) = engine
        .trace_greedy_ids_with_logits0(&pre, 32)
        .expect("trace 32 greedy ids");
    let dt = t0.elapsed().as_secs_f64();

    let sam = read_bf16_as_f32(&stages.sam_hwc);
    let clip = read_bf16_as_f32(&stages.clip_out);
    let vis = read_bf16_as_f32(&stages.vis_tokens);
    println!(
        "SAM  (len={}): mean/std={:?}, first8={:?}",
        sam.len(),
        stats(&sam),
        &sam[..8]
    );
    println!(
        "CLIP (len={}): mean/std={:?}, first8={:?}",
        clip.len(),
        stats(&clip),
        &clip[..8]
    );
    println!(
        "VIS  (len={}): mean/std={:?}, first8={:?}",
        vis.len(),
        stats(&vis),
        &vis[..8]
    );

    let mut indexed: Vec<(usize, f32)> = logits0.iter().copied().enumerate().collect();
    indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    println!("logits0 top5: {:?}", &indexed[..5]);
    println!("greedy_32_ids ({dt:.2}s): {ids:?}");

    if full {
        println!("\n=== Running full SVG trace ===");
        let res = engine
            .trace_file(Path::new(img_path), &TraceOptions::default())
            .expect("full trace");
        println!("Metrics: {:#?}", res.metrics);
        println!("Stats:   {:#?}", res.stats);
        if let Some(svg) = &res.svg {
            println!(
                "SVG preview (first 400 chars):\n{}",
                &svg[..svg.len().min(400)]
            );
            if let Some(out_path) = args
                .iter()
                .position(|a| a == "-o")
                .and_then(|i| args.get(i + 1))
            {
                std::fs::write(out_path, svg).expect("write svg");
                println!("Wrote SVG to {out_path}");
            }
        } else {
            println!(
                "INCOMPLETE SVG raw tail:\n{}",
                &res.raw_text[res.raw_text.len().saturating_sub(300)..]
            );
        }
    }
}
