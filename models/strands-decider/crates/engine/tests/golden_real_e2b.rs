//! Real-checkpoint parity & latency benchmark for
//! `StrandsAgents/strands-decider-E2B-gemma4-v2-2611` on Apple Metal 4 NAX and NVIDIA CUDA SM80+
//! (`clade:RFC-135`, `clade:RES-206`).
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
#![allow(
    clippy::disallowed_methods,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stdout
)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use serde::Deserialize;
use tensa_strands_decider::{
    DecideRequest, DecideResponse, OrderedMap, QuestionSpec, StrandsDeciderModel, render_request,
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

#[derive(Default)]
struct ParityStats {
    total_q: usize,
    top1_matches: usize,
    decisive_q: usize,
    decisive_matches: usize,
    max_prob_diff: f64,
    max_single_vs_shared_diff: f64,
}

impl ParityStats {
    fn record_vector(
        &mut self,
        vi: usize,
        label: &str,
        decisive_margin: f64,
        gv: &GoldenVector,
        shared_probs: &[Vec<f64>],
        mut single_eval: impl FnMut(usize) -> Option<Vec<f64>>,
    ) {
        for (qi, ((qname, gq), probs)) in gv.questions.iter().zip(shared_probs).enumerate() {
            let pred_top = argmax(probs);
            let ref_top = argmax(&gq.probabilities);
            let mut sorted_ref = gq.probabilities.clone();
            sorted_ref.sort_by(|a, b| b.total_cmp(a));
            let ref_margin = sorted_ref.first().copied().unwrap_or(0.0)
                - sorted_ref.get(1).copied().unwrap_or(0.0);
            if pred_top == ref_top {
                self.top1_matches += 1;
            } else {
                println!(
                    "  [{label} Near-tie v{vi}/{qname}, margin={ref_margin:.4}] pred={pred_top} \
                     ({:.4}) vs ref={ref_top} ({:.4})",
                    probs[pred_top], gq.probabilities[ref_top],
                );
            }
            if ref_margin > decisive_margin {
                self.decisive_q += 1;
                if pred_top == ref_top {
                    self.decisive_matches += 1;
                }
            }
            for (&p, &r) in probs.iter().zip(&gq.probabilities) {
                self.max_prob_diff = self.max_prob_diff.max((p - r).abs());
            }
            self.total_q += 1;

            if let Some(single_probs) = single_eval(qi) {
                for (&ps, &pb) in single_probs.iter().zip(probs.iter()) {
                    self.max_single_vs_shared_diff =
                        self.max_single_vs_shared_diff.max((ps - pb).abs());
                }
            }
        }
    }

    fn report_and_assert(
        &self,
        stage: &str,
        backend_label: &str,
        vectors: usize,
        max_prob_tol: f64,
        max_split_tol: f64,
    ) {
        println!(
            "[{stage} | {backend_label}] vectors={vectors}, questions={}, top1={}/{} ({:.1}%), \
             decisive={}/{}, max_prob_diff={:.5}, single_vs_shared_diff={:.6}",
            self.total_q,
            self.top1_matches,
            self.total_q,
            (self.top1_matches as f64 / self.total_q as f64) * 100.0,
            self.decisive_matches,
            self.decisive_q,
            self.max_prob_diff,
            self.max_single_vs_shared_diff,
        );
        assert_eq!(
            self.decisive_matches, self.decisive_q,
            "{stage} decisive mismatch"
        );
        assert!(
            self.max_prob_diff < max_prob_tol,
            "{stage} max_prob_diff too large: {}",
            self.max_prob_diff
        );
        assert!(
            self.max_single_vs_shared_diff < max_split_tol,
            "{stage} single vs shared diverged: {}",
            self.max_single_vs_shared_diff
        );
    }
}

fn find_hf_snapshot(repo_slug: &str) -> Option<PathBuf> {
    let snaps = Path::new(&std::env::var_os("HOME")?)
        .join(".cache/huggingface/hub")
        .join(format!("models--{repo_slug}"))
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snaps)
        .ok()?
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

#[cfg(feature = "cuda")]
type GpuBackend = tensa_cuda::CudaContext;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
type GpuBackend = tensa_metal::MetalContext;

#[cfg(feature = "cuda")]
fn open_backend() -> (Arc<GpuBackend>, &'static str) {
    (
        Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("CudaContext")),
        "CUDA SM80+",
    )
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
fn open_backend() -> (Arc<GpuBackend>, &'static str) {
    (
        Arc::new(tensa_metal::MetalContext::new().expect("MetalContext")),
        "Metal 4 NAX",
    )
}

fn bench_decide(
    model: &StrandsDeciderModel<GpuBackend>,
    state: &str,
    questions: OrderedMap<QuestionSpec>,
    images: Vec<String>,
    runs: usize,
    label: &str,
) -> (DecideResponse, f64, f64) {
    let req = DecideRequest {
        state: serde_json::Value::String(state.to_owned()),
        questions,
        model: None,
        images,
    };
    let warm = model
        .decide(&req, "strands-decider-e2b")
        .unwrap_or_else(|e| panic!("warmup {label}: {e}"));
    let mut times: Vec<f64> = (0..runs)
        .map(|_| {
            model
                .decide(&req, "strands-decider-e2b")
                .unwrap_or_else(|e| panic!("run {label}: {e}"))
                .usage
                .latency_ms
        })
        .collect();
    times.sort_by(f64::total_cmp);
    (warm, times[times.len() / 2], times[0])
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
    println!(
        "\n[Strands Decider v2 E2B | {backend_label}] Loaded from {} in {:.2}s (GPU weights: \
         {:.2} GiB, vision={})",
        model_dir.display(),
        t_load.elapsed().as_secs_f64(),
        model.memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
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

    // 1. 100% Exact `strands-chat` token-ID & image-span parity across ALL 490 vectors
    let (mut tok_mismatches, mut span_mismatches) = (0_usize, 0_usize);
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

    // 2. Real GPU Text Parity (25 vectors = ~75 questions)
    let eval_text = text_vectors.len().min(25);
    let mut text_stats = ParityStats::default();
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
        text_stats.record_vector(vi, "Text", 0.03, gv, &shared_probs, |qi| {
            (vi < 3).then(|| {
                model
                    .forward_token_ids(&gv.state_ids, &[q_slices[qi]], &[opt_counts[qi]])
                    .expect("forward_single")
                    .remove(0)
            })
        });
    }
    text_stats.report_and_assert(
        "2/4 Text Golden Parity",
        backend_label,
        eval_text,
        0.025,
        0.015,
    );

    // 3. Real GPU Multimodal Vision Parity across ALL 60 Image Golden Vectors
    let mut img_stats = ParityStats::default();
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
        img_stats.record_vector(vi, "Vision", 0.05, gv, &shared_probs, |qi| {
            (vi < 2 && q_slices.len() > 1).then(|| {
                model
                    .forward_token_ids_with_images(
                        &rendered.state_ids,
                        &rendered.images,
                        &[q_slices[qi]],
                        &[opt_counts[qi]],
                    )
                    .expect("forward image single")
                    .remove(0)
            })
        });
    }
    img_stats.report_and_assert(
        "3/4 Vision Golden Parity",
        backend_label,
        image_vectors.len(),
        0.05,
        0.015,
    );

    // 4. Latency Benchmarks: Text (1q & 30q) + Vision (1q & 10q)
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
                ("billing".into(), Some("payouts, invoices, ledger".into())),
                ("sales".into(), Some("pricing and contracts".into())),
                ("security".into(), Some("account compromise".into())),
                ("support".into(), Some("general questions".into())),
            ],
        ),
    );
    let (warm_1, med_1, min_1) = bench_decide(&model, bench_state, q1_map, Vec::new(), 7, "1");

    let mut q30_map = OrderedMap::new();
    for i in 0..30 {
        q30_map.push(
            format!("check_{i:02}"),
            QuestionSpec::choice(
                format!("Classify routing facet #{i} for this escalation ticket."),
                vec![
                    ("billing".into(), Some("payouts and ledger".into())),
                    ("legal".into(), Some("contract or legal threat".into())),
                    ("infra".into(), Some("HTTP 502 or webhook".into())),
                    ("support".into(), Some("general inquiry".into())),
                ],
            ),
        );
    }
    let (warm_30, med_30, _) = bench_decide(&model, bench_state, q30_map, Vec::new(), 5, "30");

    let sample_img = image_vectors[0].request.images[0].clone();
    let vis_state = "Inspect the attached screenshot.";
    let mut qv1_map = OrderedMap::new();
    qv1_map.push(
        "inspect",
        QuestionSpec::noul("Does this image show an error state or warning alert?"),
    );
    let (warm_v1, med_v1, min_v1) = bench_decide(
        &model,
        vis_state,
        qv1_map,
        vec![sample_img.clone()],
        5,
        "v1",
    );

    let mut qv10_map = OrderedMap::new();
    for i in 0..10 {
        qv10_map.push(
            format!("vis_q_{i:02}"),
            QuestionSpec::noul(format!(
                "Check visual criterion #{i} against the attached screenshot."
            )),
        );
    }
    let (warm_v10, med_v10, _) =
        bench_decide(&model, vis_state, qv10_map, vec![sample_img], 5, "v10");

    println!(
        "\n[4/4 {backend_label} Warm Latency Benchmarks]\n  Text  1 question  ({} tok) : {:.2} \
         ms  (min={:.2} ms)\n  Text 30 questions ({} state + {} q = {} tok) : {:.2} ms  ({:.2} \
         ms/q, {:.0} tok/s)\n  Image 1 question  ({} state + {} q = {} tok) : {:.2} ms  \
         (min={:.2} ms)\n  Image 10 questions ({} state + {} q = {} tok) : {:.2} ms  ({:.2} \
         ms/q)\n",
        warm_1.usage.total_tokens,
        med_1,
        min_1,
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
        min_v1,
        warm_v10.usage.state_tokens,
        warm_v10.usage.question_tokens,
        warm_v10.usage.total_tokens,
        med_v10,
        med_v10 / 10.0,
    );
}
