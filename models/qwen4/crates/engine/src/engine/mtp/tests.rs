use super::{
    DegenerateLoopDetector, PROMPT_LOOKUP_MIN_NGRAM, PromptLookupDrafter, matched_draft_len,
};

/// Deterministic uniform draws in `[0, 1)` (SplitMix64) for the sampling simulation below.
struct Uniform(u64);

impl Uniform {
    #[allow(clippy::cast_precision_loss)]
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn pick(&mut self, dist: &[f64; 3]) -> u32 {
        let u = self.next();
        if u < dist[0] {
            0
        } else if u < dist[0] + dist[1] {
            1
        } else {
            2
        }
    }
}

/// Toy main model: the next-token distribution depends on the previous token.
const fn target_dist(prev: u32) -> [f64; 3] {
    match prev {
        0 => [0.5, 0.3, 0.2],
        1 => [0.1, 0.6, 0.3],
        _ => [0.25, 0.25, 0.5],
    }
}

#[test]
fn test_should_require_strict_4gram_match_in_prompt_lookup_drafter() {
    assert_eq!(PROMPT_LOOKUP_MIN_NGRAM, 4);
    // Only a 3-gram suffix `[10, 11, 12]` matches earlier history -> must return `None`!
    let only_3gram = PromptLookupDrafter::new(&[10, 11, 12, 99, 100, 1, 2, 10, 11, 12]);
    assert_eq!(only_3gram.try_draft(2), None);

    // Strict 4-gram suffix `[10, 11, 12, 13]` matches -> returns most recent continuation!
    let mut with_4gram = PromptLookupDrafter::new(&[
        10, 11, 12, 13, 50, 51, 9, 10, 11, 12, 13, 60, 61, 7, 10, 11, 12,
    ]);
    with_4gram.extend(&[13]);
    assert_eq!(with_4gram.try_draft(2), Some(vec![60, 61]));
}

#[test]
fn test_should_count_matching_draft_prefix() {
    // verify_ids = [last_committed, d1, d2, d3]; targets[j] follows position j.
    assert_eq!(matched_draft_len(&[9, 4, 5, 6], &[4, 5, 6, 7]), 3);
    assert_eq!(matched_draft_len(&[9, 4, 5, 6], &[4, 8, 6, 7]), 1);
    assert_eq!(matched_draft_len(&[9, 4, 5, 6], &[3, 5, 6, 7]), 0);
    assert_eq!(matched_draft_len(&[9], &[4]), 0);
    assert_eq!(matched_draft_len(&[9, -1], &[u32::MAX, 0]), 0);
}

#[test]
fn test_should_keep_target_distribution_under_sample_and_match() {
    // Drafts come from a deliberately wrong, overconfident drafter (always token 0, then a
    // skewed draw), yet the emitted pair must follow p(x) * p(y | x) of the toy main model.
    let mut rng = Uniform(2026);
    let mut counts = [[0_u32; 3]; 3];
    let rounds = 400_000_u32;
    for _ in 0..rounds {
        let mut out: Vec<u32> = Vec::with_capacity(2);
        let mut last = 2_u32;
        while out.len() < 2 {
            let d1 = 0_u32;
            let d2 = rng.pick(&[0.8, 0.1, 0.1]);
            // Verify pass: the main model draws its own token after each input position.
            let t0 = rng.pick(&target_dist(last));
            let t1 = rng.pick(&target_dist(d1));
            let t2 = rng.pick(&target_dist(d2));
            let verify_ids = [
                i32::try_from(last).unwrap_or(0),
                0,
                i32::try_from(d2).unwrap_or(0),
            ];
            let targets = [t0, t1, t2];
            let accepted = matched_draft_len(&verify_ids, &targets);
            for &d in &[d1, d2][..accepted] {
                out.push(d);
            }
            out.push(targets[accepted]);
            last = targets[accepted];
        }
        counts[out[0] as usize][out[1] as usize] += 1;
    }
    let first = target_dist(2);
    for x in 0..3_u32 {
        let second = target_dist(x);
        for y in 0..3_usize {
            let expected = first[x as usize] * second[y];
            let got = f64::from(counts[x as usize][y]) / f64::from(rounds);
            assert!(
                (got - expected).abs() < 0.004,
                "pair ({x}, {y}): got {got:.4}, expected {expected:.4}"
            );
        }
    }
}

#[test]
fn test_should_detect_single_short_and_long_degenerate_loops() {
    // 1. Single-token loop (64 identical tokens)
    let mut d1 = DegenerateLoopDetector::new();
    let mut hit = None;
    for _ in 0..70 {
        if let Some(p) = d1.push(42) {
            hit = Some(p);
            break;
        }
    }
    assert_eq!(hit, Some(1));

    // 2. Short 4-token cycle repeated 16 times (64 tokens)
    let mut d4 = DegenerateLoopDetector::new();
    let mut hit4 = None;
    for i in 0..80_u32 {
        if let Some(p) = d4.push(100 + (i % 4)) {
            hit4 = Some(p);
            break;
        }
    }
    assert_eq!(hit4, Some(4));

    // 3. Long 24-token sentence repeated 6 times (144 tokens)
    let mut d24 = DegenerateLoopDetector::new();
    let mut hit24 = None;
    for i in 0..200_u32 {
        if let Some(p) = d24.push(1000 + (i % 24)) {
            hit24 = Some(p);
            break;
        }
    }
    assert_eq!(hit24, Some(24));
}

#[test]
fn test_should_not_false_positive_on_normal_or_moderately_repetitive_code() {
    let mut d = DegenerateLoopDetector::new();
    // 10 lines of identical 12-token boilerplate (120 tokens < 128 min_total) with slight
    // variation
    for line in 0..40_u32 {
        for col in 0..12_u32 {
            let tok = if col == 11 { 5000 + line } else { col + 10 };
            assert_eq!(d.push(tok), None);
        }
    }
    // Short burst of 20 spaces / newlines (< 64)
    for _ in 0..20 {
        assert_eq!(d.push(198), None);
    }
}

#[test]
fn test_should_adapt_mtp_k_with_hysteresis_and_probe() {
    use super::AdaptiveMtpController;
    let mut ctrl = AdaptiveMtpController::new(None);
    // Starts at K=2 for B <= 32 (`clade:RFC-131` M3), K=1 for B > 32.
    assert_eq!(ctrl.choose_k(4, true), 2);
    assert_eq!(ctrl.choose_k(16, true), 2);
    assert_eq!(ctrl.choose_k(32, true), 2);
    assert_eq!(ctrl.choose_k(64, true), 1);

    // Low acceptance rate drops K=2 -> K=1 -> K=0 only after min hold (>= 8 steps).
    let mut c2 = AdaptiveMtpController::new(None);
    for _ in 0..7 {
        assert_eq!(c2.choose_k(4, true), 2);
        c2.observe(0, 8);
    }
    // Step 8 crosses min_hold and drops from 2 -> 1.
    c2.observe(0, 8);
    assert_eq!(c2.choose_k(4, true), 1);
    for _ in 0..8 {
        c2.observe(0, 4);
    }
    assert_eq!(c2.choose_k(4, true), 0);

    // First call above already counted as step 1 at K=0; next 30 stay 0, step 32 probes K=1.
    for _ in 0..30 {
        assert_eq!(c2.choose_k(4, true), 0);
    }
    assert_eq!(c2.choose_k(4, true), 1);
    // High acceptance on probe immediately recovers to K=1!
    c2.observe(4, 4);
    assert_eq!(c2.choose_k(4, true), 1);

    // Throughput-driven downgrade (`clade:RFC-131` M3): if K=2 measures lower sustained tok/s
    // than K=1 on a high-batch workload even at moderate acceptance, step down after min_hold.
    let mut tp = AdaptiveMtpController::new(None);
    // Seed K=1 baseline throughput (~2400 tok/s: 32 + 24 = 56 tok in 23.3 ms), which counts as
    // step 1 of the hold window. Next 6 observations keep K=2; step 8 drops K=2 -> K=1.
    tp.observe_with_cycle_ms(24, 32, 32, 1, 23.3);
    for _ in 0..6 {
        assert_eq!(tp.choose_k(32, true), 2);
        tp.observe_with_cycle_ms(32, 64, 32, 2, 32.0);
    }
    assert_eq!(tp.choose_k(32, true), 2);
    tp.observe_with_cycle_ms(32, 64, 32, 2, 32.0);
    assert_eq!(tp.choose_k(32, true), 1);

    // Cross-bucket isolation (`clade:RFC-132`): observing lower aggregate tok/s at B=4 must
    // NEVER poison B=32 into downgrading K=2 -> K=1!
    let mut cross = AdaptiveMtpController::new(None);
    for _ in 0..10 {
        cross.observe_with_cycle_ms(6, 8, 4, 2, 10.0); // ~1000 tok/s aggregate at B=4
    }
    assert_eq!(cross.choose_k(32, true), 2);
    // Switching to B=32 clears B=4's EWMA throughput bucket; one K=1 sample + high K=2 samples
    // at B=32 must stay at K=2.
    cross.observe_with_cycle_ms(22, 32, 32, 1, 22.0); // ~2454 tok/s at B=32
    for _ in 0..10 {
        cross.observe_with_cycle_ms(42, 64, 32, 2, 23.0); // ~3217 tok/s at B=32
    }
    assert_eq!(cross.choose_k(32, true), 2);

    // Explicit override always wins (capped by capability).
    let mut ov = AdaptiveMtpController::new(Some(0));
    assert_eq!(ov.choose_k(4, true), 0);
    ov.observe(8, 8);
    assert_eq!(ov.choose_k(4, true), 0);
    let mut ov3 = AdaptiveMtpController::new(Some(3));
    assert_eq!(ov3.choose_k_max(32, 3), 3);
    assert_eq!(ov3.choose_k_max(32, 2), 2);

    // Automatic mode never promotes K=2 -> K=3 (`clade:RFC-132`): K=3 is opt-in via explicit
    // `TENSA_BATCHED_MTP_K=3` override so B=8 runs cannot poison subsequent B=16/32 bursts.
    let mut c3 = AdaptiveMtpController::new(None);
    for _ in 0..16 {
        c3.observe_with_cycle_ms(52, 64, 8, 2, 12.0);
    }
    assert_eq!(c3.choose_k_max(8, 3), 2);
}

#[test]
fn test_should_select_optimal_depth_via_dinkelbach_across_hardware_and_regimes() {
    use super::{AdaptiveDraftVocab, DinkelbachDepthModel};

    // 1. Non-NAX chip (e.g. M2 Max): high marginal verify cost (c0=16 ms, c1=5.5 ms/draft),
    //    moderate acceptance -> should prefer K=1 or K=2, NOT K=3!
    let mut m2 = DinkelbachDepthModel::new_enabled(3);
    for step in 0..24 {
        let k = m2.choose_k(3);
        let cycle_ms = 16.0 + 5.5 * (k as f32);
        let acc = match (k, step % 4) {
            (0, _) => 0,
            (1, 0) => 0,
            (1, _) => 1,
            (2, 0) => 0,
            (2, 1) => 1,
            (2, _) => 2,
            (_, 0) => 0,
            (_, 1) => 1,
            (_, 2) => 2,
            _ => 2,
        };
        m2.observe(k, acc.min(k), cycle_ms);
    }
    let steady_k = m2.choose_k(3);
    assert!(
        steady_k <= 2,
        "non-NAX high-slope hardware should avoid K=3, got K={steady_k} (c0={:.2}, c1={:.2}, \
         pos_acc={:?})",
        m2.c0_ms,
        m2.c1_ms,
        m2.pos_acc,
    );

    // 2. M5 Pro NAX chip: low marginal cost (c0=11.0 ms, c1=1.4 ms/draft), high-acceptance code ->
    //    should sustain K=3!
    let mut m5_code = DinkelbachDepthModel::new_enabled(3);
    for _ in 0..20 {
        let k = m5_code.choose_k(3);
        let cycle_ms = 11.0 + 1.4 * (k as f32);
        m5_code.observe(k, k, cycle_ms);
    }
    assert_eq!(m5_code.choose_k(3), 3);

    // 3. Collapsed acceptance (0% accepted) -> drops all the way to K=0.
    let mut collapse = DinkelbachDepthModel::new_enabled(3);
    for _ in 0..24 {
        let k = collapse.choose_k(3);
        let cycle_ms = 11.0 + 3.0 * (k as f32);
        collapse.observe(k, 0, cycle_ms);
    }
    assert_eq!(collapse.choose_k(3), 0);

    // 4. Adaptive BPE vocabulary tiering widens monotonically and ignores out-of-shortlist IDs.
    let mut vocab = AdaptiveDraftVocab::new_enabled();
    assert_eq!(vocab.active_vocab(151_680), 32_768);
    vocab.observe_tokens(&[100, 15_000, 248_044], 151_680);
    assert_eq!(vocab.active_vocab(151_680), 32_768);
    vocab.observe_tokens(&[40_000], 151_680);
    assert_eq!(vocab.active_vocab(151_680), 49_152);
    vocab.observe_tokens(&[120_000], 151_680);
    assert_eq!(vocab.active_vocab(151_680), 151_680);
}
