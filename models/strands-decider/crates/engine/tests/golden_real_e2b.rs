//! Real-checkpoint parity & latency benchmark for
//! `StrandsAgents/strands-decider-E2B-gemma4-v2-2611` on Apple Metal 4 NAX and NVIDIA CUDA SM80+
//! (`clade:RFC-135`, `clade:RES-206`).
//!
//! Verifies:
//! 1. 100% exact `strands-chat` token-ID & image-span parity across ALL 490 `golden_vectors.jsonl`
//!    (430 text-only + 60 multimodal image vectors).
//! 2. Real GPU probability & Top-1 parity on text vectors AND all 60 multimodal image vectors
//!    (including single-question `StateSplit` vs multi-question `shared_prefix` cross-check).
//! 3. Warm hardware latency for:
//!    - 1 text question (173 tokens)
//!    - 30 text questions sharing 1 state (2,625 tokens)
//!    - 1 image + text question (266 soft tokens / 2,394 patches)
//!    - 1 image + 10 text questions sharing 1 image state
//!
//! Run serially on a 64 GB Mac (`--test-threads=1`):
//! ```bash
//! cargo test --release -p strands-decider --test golden_real_e2b -- --ignored --nocapture --test-threads=1
//! ```
//! Or on NVIDIA CUDA (A100):
//! ```bash
//! cargo test --release -p strands-decider --features cuda --test golden_real_e2b -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use serde::Deserialize;
use tensa_strands_decider::{
    DecideRequest, OrderedMap, QuestionSpec, StrandsDeciderModel, render_request,
};

#[derive(Debug, Deserialize)]
struct GoldenQuestion {
    question_ids: Vec<u32>,
    codes: Vec<String>,
    probabilities: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct GoldenImageRef {
    span: [usize; 2],
}

#[derive(Debug, Deserialize)]
struct GoldenVector {
    request: DecideRequest,
    state_ids: Vec<u32>,
    #[serde(default)]
    images: Vec<GoldenImageRef>,
    questions: OrderedMap<GoldenQuestion>,
}

fn find_hf_snapshot(repo_slug: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let snaps = Path::new(&home)
        .join(".cache/huggingface/hub")
        .join(format!("models--{repo_slug}"))
        .join("snapshots");
    let entries = std::fs::read_dir(&snaps).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.pop()
}

fn argmax(xs: &[f64]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

fn median_ms(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

#[cfg(feature = "cuda")]
fn open_backend() -> (Arc<tensa_cuda::CudaContext>, &'static str) {
    (
        Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("CudaContext")),
        "CUDA SM80+",
    )
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
fn open_backend() -> (Arc<tensa_metal::MetalContext>, &'static str) {
    (
        Arc::new(tensa_metal::MetalContext::new().expect("MetalContext")),
        "Metal 4 NAX",
    )
}

#[test]
#[ignore = "loads real ~9 GiB Strands Decider v2 E2B checkpoint on GPU; run with --ignored \
            --test-threads=1"]
fn test_should_match_official_e2b_golden_vectors_and_benchmark_on_gpu() {
    let model_dir = std::env::var("STRANDS_DECIDER_DIR")
        .map(PathBuf::from)
        .ok()
        .or_else(|| find_hf_snapshot("StrandsAgents--strands-decider-E2B-gemma4-v2-2611"))
        .expect("strands-decider-E2B-gemma4-v2-2611 not found in HF cache");

    let (dev, backend_label) = open_backend();
    let t_load = Instant::now();
    let model = StrandsDeciderModel::load(dev, &model_dir).expect("load StrandsDeciderModel");
    let load_s = t_load.elapsed().as_secs_f64();
    let mem_gib = model.memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "\n[Strands Decider v2 E2B | {backend_label}] Loaded from {} in {:.2}s (GPU weights: \
         {:.2} GiB, vision={})",
        model_dir.display(),
        load_s,
        mem_gib,
        model.supports_images(),
    );
    assert!(
        model.supports_images(),
        "E2B checkpoint must load vision_tower"
    );

    let golden_raw =
        std::fs::read_to_string(model_dir.join("golden_vectors.jsonl")).expect("read golden");
    let all_vectors: Vec<GoldenVector> = golden_raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<GoldenVector>(l).expect("parse golden vector"))
        .collect();
    let text_vectors: Vec<&GoldenVector> = all_vectors
        .iter()
        .filter(|v| v.images.is_empty() && v.request.images.is_empty())
        .collect();
    let image_vectors: Vec<&GoldenVector> = all_vectors
        .iter()
        .filter(|v| !v.images.is_empty() || !v.request.images.is_empty())
        .collect();
    assert!(!text_vectors.is_empty(), "no text golden vectors");
    assert!(!image_vectors.is_empty(), "no image golden vectors");

    // -----------------------------------------------------------------------
    // 1. 100% Exact `strands-chat` token-ID & image-span parity across ALL 490 vectors
    // -----------------------------------------------------------------------
    let mut tok_mismatches = 0_usize;
    let mut span_mismatches = 0_usize;
    for (vi, gv) in all_vectors.iter().enumerate() {
        let rendered = render_request(
            &gv.request,
            model.tokenizer(),
            model.config().decision.max_length_validated,
        )
        .expect("render_request");
        if rendered.state_ids != gv.state_ids {
            if tok_mismatches < 3 {
                println!(
                    "  [state_ids mismatch v{vi}] ours(len={}) vs ref(len={})",
                    rendered.state_ids.len(),
                    gv.state_ids.len(),
                );
            }
            tok_mismatches += 1;
        }
        if rendered.images.len() != gv.images.len() {
            span_mismatches += 1;
        } else {
            for (ri, gi) in rendered.images.iter().zip(&gv.images) {
                if [ri.span_start, ri.span_start + ri.num_soft_tokens] != gi.span {
                    if span_mismatches < 3 {
                        println!(
                            "  [image span mismatch v{vi}] ours=[{}, {}] vs ref={:?}",
                            ri.span_start,
                            ri.span_start + ri.num_soft_tokens,
                            gi.span
                        );
                    }
                    span_mismatches += 1;
                }
            }
        }
        for (rq, (gname, gq)) in rendered.questions.iter().zip(gv.questions.iter()) {
            assert_eq!(&rq.name, gname);
            if rq.question_ids != gq.question_ids {
                tok_mismatches += 1;
            }
        }
    }
    println!(
        "[1/4 Tokenization & Image-Span Parity] checked {} vectors ({} text + {} image) -> \
         tok_mismatches={tok_mismatches}, span_mismatches={span_mismatches}",
        all_vectors.len(),
        text_vectors.len(),
        image_vectors.len(),
    );
    assert_eq!(tok_mismatches, 0, "all 490 prompts must match 100%");
    assert_eq!(span_mismatches, 0, "all 60 image spans must match 100%");

    // -----------------------------------------------------------------------
    // 2. Real GPU Text Parity (25 vectors = ~75 questions)
    // -----------------------------------------------------------------------
    let eval_text = text_vectors.len().min(25);
    let mut total_q = 0_usize;
    let mut top1_matches = 0_usize;
    let mut decisive_q = 0_usize;
    let mut decisive_matches = 0_usize;
    let mut max_prob_diff = 0.0_f64;
    let mut max_single_vs_shared_diff = 0.0_f64;

    for (vi, gv) in text_vectors.iter().take(eval_text).enumerate() {
        let q_slices: Vec<&[u32]> = gv
            .questions
            .iter()
            .map(|(_, q)| q.question_ids.as_slice())
            .collect();
        let opt_counts: Vec<usize> = gv.questions.iter().map(|(_, q)| q.codes.len()).collect();

        let shared_probs = model
            .forward_token_ids(&gv.state_ids, &q_slices, &opt_counts)
            .expect("forward_shared_prefix");

        for (qi, ((qname, gq), probs)) in gv.questions.iter().zip(&shared_probs).enumerate() {
            let pred_top = argmax(probs);
            let ref_top = argmax(&gq.probabilities);
            let mut sorted_ref = gq.probabilities.clone();
            sorted_ref.sort_by(|a, b| b.total_cmp(a));
            let ref_margin = sorted_ref.first().copied().unwrap_or(0.0)
                - sorted_ref.get(1).copied().unwrap_or(0.0);
            if pred_top == ref_top {
                top1_matches += 1;
            } else {
                println!(
                    "  [Text Near-tie v{vi}/{qname}, margin={ref_margin:.4}] pred={pred_top} vs \
                     ref={ref_top}"
                );
            }
            if ref_margin > 0.03 {
                decisive_q += 1;
                if pred_top == ref_top {
                    decisive_matches += 1;
                }
            }
            for (&p, &r) in probs.iter().zip(&gq.probabilities) {
                max_prob_diff = max_prob_diff.max((p - r).abs());
            }
            total_q += 1;

            if vi < 3 {
                let single_probs = model
                    .forward_token_ids(&gv.state_ids, &[q_slices[qi]], &[opt_counts[qi]])
                    .expect("forward_single");
                for (&ps, &pb) in single_probs[0].iter().zip(probs.iter()) {
                    max_single_vs_shared_diff = max_single_vs_shared_diff.max((ps - pb).abs());
                }
            }
        }
    }
    println!(
        "[2/4 Text Golden Parity | {backend_label}] vectors={eval_text}, questions={total_q}, \
         top1={top1_matches}/{total_q} ({:.1}%), decisive={decisive_matches}/{decisive_q}, \
         max_prob_diff={max_prob_diff:.5}, single_vs_shared_diff={max_single_vs_shared_diff:.6}",
        (top1_matches as f64 / total_q as f64) * 100.0,
    );
    assert_eq!(decisive_matches, decisive_q);
    assert!(
        max_prob_diff < 0.025,
        "text max_prob_diff too large: {max_prob_diff}"
    );
    assert!(
        max_single_vs_shared_diff < 0.015,
        "text single vs shared diverged: {max_single_vs_shared_diff}"
    );

    // -----------------------------------------------------------------------
    // 3. Real GPU Multimodal Vision Parity across ALL 60 Image Golden Vectors!
    // -----------------------------------------------------------------------
    let mut img_total_q = 0_usize;
    let mut img_top1 = 0_usize;
    let mut img_decisive_q = 0_usize;
    let mut img_decisive_ok = 0_usize;
    let mut img_max_prob_diff = 0.0_f64;
    let mut img_single_vs_shared = 0.0_f64;

    for (vi, gv) in image_vectors.iter().enumerate() {
        let rendered = render_request(
            &gv.request,
            model.tokenizer(),
            model.config().decision.max_length_validated,
        )
        .expect("render image vector");
        let q_slices: Vec<&[u32]> = rendered
            .questions
            .iter()
            .map(|q| q.question_ids.as_slice())
            .collect();
        let opt_counts: Vec<usize> = rendered.questions.iter().map(|q| q.options.len()).collect();

        let shared_probs = model
            .forward_token_ids_with_images(
                &rendered.state_ids,
                &rendered.images,
                &q_slices,
                &opt_counts,
            )
            .expect("forward image shared_prefix");

        for (qi, ((qname, gq), probs)) in gv.questions.iter().zip(&shared_probs).enumerate() {
            let pred_top = argmax(probs);
            let ref_top = argmax(&gq.probabilities);
            let mut sorted_ref = gq.probabilities.clone();
            sorted_ref.sort_by(|a, b| b.total_cmp(a));
            let ref_margin = sorted_ref.first().copied().unwrap_or(0.0)
                - sorted_ref.get(1).copied().unwrap_or(0.0);
            if pred_top == ref_top {
                img_top1 += 1;
            } else {
                println!(
                    "  [Vision Near-tie v{vi}/{qname}, margin={ref_margin:.4}] pred={pred_top} \
                     ({:.4}) vs ref={ref_top} ({:.4})\n    ours={probs:.4?}\n    ref ={:.4?}",
                    probs[pred_top], gq.probabilities[ref_top], gq.probabilities
                );
            }
            if ref_margin > 0.05 {
                img_decisive_q += 1;
                if pred_top == ref_top {
                    img_decisive_ok += 1;
                }
            }
            for (&p, &r) in probs.iter().zip(&gq.probabilities) {
                img_max_prob_diff = img_max_prob_diff.max((p - r).abs());
            }
            img_total_q += 1;

            if vi < 2 && q_slices.len() > 1 {
                let single_probs = model
                    .forward_token_ids_with_images(
                        &rendered.state_ids,
                        &rendered.images,
                        &[q_slices[qi]],
                        &[opt_counts[qi]],
                    )
                    .expect("forward image single");
                for (&ps, &pb) in single_probs[0].iter().zip(probs.iter()) {
                    img_single_vs_shared = img_single_vs_shared.max((ps - pb).abs());
                }
            }
        }
    }
    println!(
        "[3/4 Vision Golden Parity | {backend_label}] vectors={}, questions={img_total_q}, \
         top1={img_top1}/{img_total_q} ({:.1}%), decisive={img_decisive_ok}/{img_decisive_q}, \
         max_prob_diff={img_max_prob_diff:.5}, single_vs_shared_diff={img_single_vs_shared:.6}",
        image_vectors.len(),
        (img_top1 as f64 / img_total_q as f64) * 100.0,
    );
    assert_eq!(
        img_decisive_ok, img_decisive_q,
        "all decisive vision Top-1 decisions must match golden vectors"
    );
    assert!(
        img_max_prob_diff < 0.05,
        "vision max_prob_diff too large: {img_max_prob_diff}"
    );
    assert!(
        img_single_vs_shared < 0.015,
        "vision single vs shared diverged: {img_single_vs_shared}"
    );

    // -----------------------------------------------------------------------
    // 4. Latency Benchmarks: Text (1q & 30q) + Vision (1q & 10q)
    // -----------------------------------------------------------------------
    let bench_state = "Customer ticket #84729: Hi team, my company's automated payouts have been \
                       failing with HTTP 502 since Tuesday morning. We have 140 contractors \
                       waiting on invoices totaling 82,000 USD and our finance director is \
                       escalating to legal if this isn't resolved before 5pm today. Please check \
                       our Stripe Connect webhook configuration and payout ledger immediately.";

    let mut q1_map = OrderedMap::new();
    q1_map.push(
        "route",
        QuestionSpec::choice(
            "Which team should handle this ticket?",
            vec![
                (
                    "billing".to_owned(),
                    Some("payouts, invoices, ledger".to_owned()),
                ),
                ("sales".to_owned(), Some("pricing and contracts".to_owned())),
                ("security".to_owned(), Some("account compromise".to_owned())),
                ("support".to_owned(), Some("general questions".to_owned())),
            ],
        ),
    );
    let req_1 = DecideRequest {
        state: serde_json::Value::String(bench_state.to_owned()),
        questions: q1_map,
        model: None,
        images: Vec::new(),
    };
    let warm_1 = model
        .decide(&req_1, "strands-decider-e2b")
        .expect("warmup 1");
    let mut times_1 = Vec::new();
    for _ in 0..7 {
        let r = model.decide(&req_1, "strands-decider-e2b").expect("run 1");
        times_1.push(r.usage.latency_ms);
    }
    let med_1 = median_ms(&mut times_1);

    let mut q30_map = OrderedMap::new();
    for i in 0..30 {
        q30_map.push(
            format!("check_{i:02}"),
            QuestionSpec::choice(
                format!("Classify routing facet #{i} for this escalation ticket."),
                vec![
                    ("billing".to_owned(), Some("payouts and ledger".to_owned())),
                    (
                        "legal".to_owned(),
                        Some("contract or legal threat".to_owned()),
                    ),
                    ("infra".to_owned(), Some("HTTP 502 or webhook".to_owned())),
                    ("support".to_owned(), Some("general inquiry".to_owned())),
                ],
            ),
        );
    }
    let req_30 = DecideRequest {
        state: serde_json::Value::String(bench_state.to_owned()),
        questions: q30_map,
        model: None,
        images: Vec::new(),
    };
    let warm_30 = model
        .decide(&req_30, "strands-decider-e2b")
        .expect("warmup 30");
    let mut times_30 = Vec::new();
    for _ in 0..5 {
        let r = model
            .decide(&req_30, "strands-decider-e2b")
            .expect("run 30");
        times_30.push(r.usage.latency_ms);
    }
    let med_30 = median_ms(&mut times_30);

    // Vision benchmark using the first real 266-soft-token image from golden_vectors.jsonl!
    let sample_img = image_vectors[0].request.images[0].clone();
    let mut qv1_map = OrderedMap::new();
    qv1_map.push(
        "inspect",
        QuestionSpec::noul("Does this image show an error state or warning alert?"),
    );
    let req_v1 = DecideRequest {
        state: serde_json::Value::String("Inspect the attached screenshot.".to_owned()),
        questions: qv1_map,
        model: None,
        images: vec![sample_img.clone()],
    };
    let warm_v1 = model
        .decide(&req_v1, "strands-decider-e2b")
        .expect("warmup v1");
    let mut times_v1 = Vec::new();
    for _ in 0..5 {
        let r = model
            .decide(&req_v1, "strands-decider-e2b")
            .expect("run v1");
        times_v1.push(r.usage.latency_ms);
    }
    let med_v1 = median_ms(&mut times_v1);

    let mut qv10_map = OrderedMap::new();
    for i in 0..10 {
        qv10_map.push(
            format!("vis_q_{i:02}"),
            QuestionSpec::noul(format!(
                "Check visual criterion #{i} against the attached screenshot."
            )),
        );
    }
    let req_v10 = DecideRequest {
        state: serde_json::Value::String("Inspect the attached screenshot.".to_owned()),
        questions: qv10_map,
        model: None,
        images: vec![sample_img],
    };
    let warm_v10 = model
        .decide(&req_v10, "strands-decider-e2b")
        .expect("warmup v10");
    let mut times_v10 = Vec::new();
    for _ in 0..5 {
        let r = model
            .decide(&req_v10, "strands-decider-e2b")
            .expect("run v10");
        times_v10.push(r.usage.latency_ms);
    }
    let med_v10 = median_ms(&mut times_v10);

    println!(
        "\n[4/4 {backend_label} Warm Latency Benchmarks]\n  Text  1 question  ({} tok) : {:.2} \
         ms  (min={:.2} ms)\n  Text 30 questions ({} state + {} q = {} tok) : {:.2} ms  ({:.2} \
         ms/q, {:.0} tok/s)\n  Image 1 question  ({} state + {} q = {} tok) : {:.2} ms  \
         (min={:.2} ms)\n  Image 10 questions ({} state + {} q = {} tok) : {:.2} ms  ({:.2} \
         ms/q)\n",
        warm_1.usage.total_tokens,
        med_1,
        times_1[0],
        warm_30.usage.state_tokens,
        warm_30.usage.question_tokens,
        warm_30.usage.total_tokens,
        med_30,
        med_30 / 30.0,
        (warm_30.usage.total_tokens as f64) / (med_30 / 1000.0),
        warm_v1.usage.state_tokens,
        warm_v1.usage.question_tokens,
        warm_v1.usage.total_tokens,
        med_v1,
        times_v1[0],
        warm_v10.usage.state_tokens,
        warm_v10.usage.question_tokens,
        warm_v10.usage.total_tokens,
        med_v10,
        med_v10 / 10.0,
    );
}
