//! Unit tests for `PrefixCache`, multi-agent admission governance, pin-cap TTL expiry,
//! multimodal image-span prefix isolation, and deadlock-free actor shutdown.
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use tensa_qwen4::core::SamplingParams;
use tokio::sync::mpsc;

use super::{
    ActorCommand, ActorHandle, ContextOpError, EngineActor, EngineInfo, GenerateCommand,
    LivenessGuard, LoadedQwen4Engine, default_max_active_sessions, default_prefix_cache_tokens,
    prefix::{PrefixCache, PrefixKind},
    scheduler::{select_next_admissible_index, should_wait_for_leader},
};

fn dummy_gen(prompt_ids: Vec<u32>) -> GenerateCommand {
    let (tx, _rx) = mpsc::unbounded_channel();
    GenerateCommand {
        prompt_ids,
        checkpoint_offsets: Vec::new(),
        image_spans: Vec::new(),
        images: Vec::new(),
        base_state_id: None,
        save_state: false,
        cache_drop: false,
        requested_state_id: None,
        params: SamplingParams::default(),
        matcher: None,
        matcher_activate_after: None,
        cancel: Arc::new(AtomicBool::new(false)),
        tx,
    }
}

#[test]
fn test_should_scale_prefix_budget_and_active_sessions_by_working_set() {
    const GIB: u64 = 1024 * 1024 * 1024;
    assert_eq!(default_prefix_cache_tokens(32 * GIB), 131_072);
    assert_eq!(default_prefix_cache_tokens(48 * GIB), 262_144);
    assert_eq!(default_prefix_cache_tokens(96 * GIB), 524_288);
    assert_eq!(default_prefix_cache_tokens(160 * GIB), 1_048_576);

    assert_eq!(default_max_active_sessions(32 * GIB), 4);
    assert_eq!(default_max_active_sessions(48 * GIB), 8);
    assert_eq!(default_max_active_sessions(96 * GIB), 64);
}

#[test]
fn test_should_keep_both_concurrent_agents_cached_and_prune_superseded_ancestors() {
    let mut cache: PrefixCache<u32> = PrefixCache::new(16, 200);
    let sys: Vec<u32> = (1..=30).collect();

    cache.insert(sys.clone(), 100, PrefixKind::SystemHeader, None);

    let mut a1_pre = sys.clone();
    a1_pre.extend(1000..1020);
    let mut a1_full = a1_pre.clone();
    a1_full.extend(2000..2010);
    cache.insert(a1_pre.clone(), 1, PrefixKind::PreGen, None);
    cache.insert(
        a1_full.clone(),
        2,
        PrefixKind::Conversation,
        Some(a1_pre.len()),
    );

    let mut b1_pre = sys.clone();
    b1_pre.extend(3000..3020);
    let mut b1_full = b1_pre.clone();
    b1_full.extend(4000..4010);
    cache.insert(b1_pre.clone(), 3, PrefixKind::PreGen, None);
    cache.insert(
        b1_full.clone(),
        4,
        PrefixKind::Conversation,
        Some(b1_pre.len()),
    );

    let mut new_agent_prompt = sys.clone();
    new_agent_prompt.extend(9000..9010);
    let hit_sys = cache
        .match_longest_with_mm(&new_agent_prompt, &[], |v| Ok::<_, ()>(*v))
        .ok()
        .flatten();
    assert_eq!(hit_sys, Some((100, 30)));

    let mut a2_pre = a1_full.clone();
    a2_pre.extend(5000..5010);
    cache.insert(a2_pre.clone(), 5, PrefixKind::PreGen, None);
    assert!(
        !cache.entries.iter().any(|e| e.cache == 1 || e.cache == 2),
        "superseded same-session ancestors must be pruned"
    );

    let mut b2_prompt = b1_full.clone();
    b2_prompt.extend(6000..6010);
    let hit_b = cache
        .match_longest_with_mm(&b2_prompt, &[], |v| Ok::<_, ()>(*v))
        .ok()
        .flatten();
    assert_eq!(hit_b, Some((4, b1_full.len())));
}

#[test]
fn test_should_stop_engine_actor_without_deadlock_when_handle_cloned() {
    let (tx, rx) = flume::bounded::<ActorCommand>(4);
    let shutdown = Arc::new(AtomicBool::new(false));
    let alive = Arc::new(AtomicBool::new(true));
    let shutdown_bg = Arc::clone(&shutdown);
    let alive_bg = Arc::clone(&alive);
    let join = thread::spawn(move || {
        let _guard = LivenessGuard(alive_bg);
        while !shutdown_bg.load(Ordering::Acquire) {
            match rx.recv() {
                Ok(ActorCommand::Shutdown) | Err(_) => break,
                Ok(_) => {}
            }
        }
    });
    let actor = EngineActor::from_test_parts(
        ActorHandle::from_parts_with_alive(
            tx,
            EngineInfo {
                chip_brand: "Test".to_owned(),
                nax_verified: false,
                mtp_available: false,
                mtp_draft_depth: 0,
                num_layers: 1,
                vocab_size: 100,
                supports_vision: false,
                image_token_id: tensa_qwen4::engine::DEFAULT_IMAGE_TOKEN_ID,
                vision_config: None,
            },
            Arc::clone(&alive),
        ),
        1024,
        shutdown,
        join,
    );
    let loaded = LoadedQwen4Engine::from_actor(actor, 0);
    let leaked_handle = loaded.handle();
    drop(loaded);
    assert!(
        !leaked_handle.is_alive(),
        "actor thread must exit cleanly even when a cloned handle is still held"
    );
}

#[test]
fn test_should_enforce_pin_max_frac_50_percent_and_ttl_expiry_and_eviction_protection() {
    let mut cache: PrefixCache<u32> = PrefixCache::new(8, 200);
    let t0 = Instant::now();
    let p1: Vec<u32> = (1..=60).collect();
    let p2: Vec<u32> = (101..=160).collect();
    let p3: Vec<u32> = (201..=250).collect();
    cache.insert(p1.clone(), 1, PrefixKind::Conversation, None);
    cache.insert(p2.clone(), 2, PrefixKind::Conversation, None);

    let list0 = cache.list_contexts(t0);
    assert_eq!(list0.max_pinned_tokens, 100);
    let id1 = list0.contexts[0].id.clone();
    let id2 = list0.contexts[1].id.clone();

    let pinned1 = cache
        .pin_context(&id1, Some(Duration::from_secs(10)), t0)
        .expect("pin id1 within 50% cap");
    assert!(pinned1.pinned);

    assert!(matches!(
        cache.pin_context(&id2, None, t0),
        Err(ContextOpError::PinBudgetExceeded(_))
    ));

    cache.insert(p3.clone(), 3, PrefixKind::Conversation, None);
    let p4: Vec<u32> = (301..=380).collect();
    cache.insert(p4, 4, PrefixKind::Conversation, None);
    let after_churn = cache.list_contexts(t0);
    assert!(
        after_churn.contexts.iter().any(|c| c.id == id1 && c.pinned),
        "pinned context must never be evicted before TTL expiry"
    );

    let after_ttl = cache.list_contexts(t0 + Duration::from_secs(11));
    assert_eq!(after_ttl.pinned_tokens, 0);
    assert!(after_ttl.contexts.iter().all(|c| !c.pinned));
}

#[test]
fn test_should_deduplicate_fanout_prefill_via_wait_for_leader_without_hol_blocking() {
    let shared_prefix: Vec<u32> = (0..1_200).collect();
    let mut leader_prompt = shared_prefix.clone();
    leader_prompt.extend(50_000..50_064);
    let mut follower_prompt = shared_prefix.clone();
    follower_prompt.extend(60_000..60_064);
    let unrelated_long: Vec<u32> = (90_000..91_300).collect();

    assert!(should_wait_for_leader(
        &follower_prompt,
        &[leader_prompt.as_slice()],
        0
    ));
    assert!(!should_wait_for_leader(
        &follower_prompt,
        &[leader_prompt.as_slice()],
        1_100
    ));

    let cache: PrefixCache<u32> = PrefixCache::new(8, 16_384);
    let mut pending = VecDeque::new();
    pending.push_back(dummy_gen(follower_prompt));
    pending.push_back(dummy_gen(unrelated_long));

    let pick = select_next_admissible_index(&pending, &[leader_prompt.as_slice()], &cache, 0);
    assert_eq!(pick, Some((1, false)));
    pending.remove(1);

    assert_eq!(
        select_next_admissible_index(&pending, &[leader_prompt.as_slice()], &cache, 0),
        None
    );

    let pick_after = select_next_admissible_index(&pending, &[], &cache, 0);
    assert_eq!(pick_after, Some((0, false)));
}

#[test]
fn test_should_prioritize_short_prompts_with_fairness_cap() {
    let cache: PrefixCache<u32> = PrefixCache::new(8, 16_384);
    let mut pending = VecDeque::new();
    pending.push_back(dummy_gen((0..2_000).collect()));
    pending.push_back(dummy_gen((5_000..5_200).collect()));

    assert_eq!(
        select_next_admissible_index(&pending, &[], &cache, 0),
        Some((1, true))
    );
    assert_eq!(
        select_next_admissible_index(&pending, &[], &cache, 8),
        Some((0, false))
    );
}

#[test]
fn test_should_prevent_prefix_cache_collision_across_distinct_images_with_identical_tokens() {
    use tensa_qwen4::core::ImageSpanMeta;

    let mut cache: PrefixCache<u32> = PrefixCache::new(8, 16_384);
    let mut prompt_a: Vec<u32> = (0..10).collect();
    prompt_a.resize(10 + 32, 248_056);
    prompt_a.extend(100..110);
    let span_a = vec![ImageSpanMeta {
        token_start: 10,
        num_tokens: 32,
        grid_t: 1,
        grid_h: 8,
        grid_w: 16,
        digest: [0xAA; 32],
    }];
    let span_b = vec![ImageSpanMeta {
        token_start: 10,
        num_tokens: 32,
        grid_t: 1,
        grid_h: 8,
        grid_w: 16,
        digest: [0xBB; 32],
    }];

    cache.insert_mm(
        prompt_a.clone(),
        span_a.clone(),
        1,
        PrefixKind::Conversation,
        None,
    );

    let mut followup_a = prompt_a.clone();
    followup_a.extend(200..210);
    assert_eq!(
        cache.longest_match_len_mm(&followup_a, &span_a),
        prompt_a.len()
    );
    let hit_a = cache
        .match_longest_with_mm(&followup_a, &span_a, |v| Ok::<_, ()>(*v))
        .expect("match");
    assert_eq!(hit_a, Some((1, prompt_a.len())));

    assert_eq!(cache.longest_match_len_mm(&followup_a, &span_b), 0);
    let hit_b = cache
        .match_longest_with_mm(&followup_a, &span_b, |v| Ok::<_, ()>(*v))
        .expect("match");
    assert_eq!(hit_b, None);

    let short_mid_img = prompt_a[..20].to_vec();
    cache.insert_mm(short_mid_img, Vec::new(), 2, PrefixKind::SystemHeader, None);
    assert_eq!(
        cache.longest_match_len_mm(&followup_a, &span_b),
        0,
        "mid-image prefix split must be rejected"
    );
}
