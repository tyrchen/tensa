use std::{
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

use axum::http::StatusCode;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use tensa_f5_tts::encode_wav_pcm16_24k_bytes;
use tokio::sync::mpsc;

use super::{
    F5StreamEvent,
    actor::{MAX_F5_CHUNKS_PER_REQUEST, send_stream_event_bounded, validate_chunk_budget},
    voices::{
        SaveF5VoiceRequest, delete_f5tts_voice_in_dir, get_f5tts_voice_audio_in_dir,
        save_f5tts_voice_in_dir,
    },
};

#[tokio::test]
async fn test_f5tts_voice_http_handlers_full_lifecycle_and_validation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path().to_path_buf();

    let samples: Vec<f32> = (0..4800)
        .map(|i| ((i as f32) * 0.04).sin() * 0.25)
        .collect();
    let wav_bytes = encode_wav_pcm16_24k_bytes(&samples).expect("wav");
    let zeros = vec![0u8; 16 * 4 * 4];
    let tv = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![16, 4], &zeros)
        .expect("tv");
    let lora_bytes = safetensors::serialize([("blocks.0.attn.to_q.lora_a", tv)], None).expect("st");

    let bad = save_f5tts_voice_in_dir(
        root.clone(),
        SaveF5VoiceRequest {
            name: "../escape".to_owned(),
            description: None,
            ref_text: "hello".to_owned(),
            ref_audio_base64: BASE64.encode(&wav_bytes),
            lora_base64: None,
            lora_rank: 16,
            lora_alpha: 32.0,
            default_steps: None,
            default_cfg: None,
        },
    )
    .await;
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

    let created = save_f5tts_voice_in_dir(
        root.clone(),
        SaveF5VoiceRequest {
            name: "studio_speaker".to_owned(),
            description: Some("Bilingual LoRA".to_owned()),
            ref_text: "Hello world.".to_owned(),
            ref_audio_base64: BASE64.encode(&wav_bytes),
            lora_base64: Some(BASE64.encode(&lora_bytes)),
            lora_rank: 16,
            lora_alpha: 32.0,
            default_steps: Some(6),
            default_cfg: Some(0.0),
        },
    )
    .await;
    assert_eq!(created.status(), StatusCode::CREATED);

    let audio = get_f5tts_voice_audio_in_dir(root.clone(), "studio_speaker".to_owned()).await;
    assert_eq!(audio.status(), StatusCode::OK);

    let del = delete_f5tts_voice_in_dir(root.clone(), "studio_speaker".to_owned()).await;
    assert_eq!(del.status(), StatusCode::OK);
    assert!(!root.join("studio_speaker").exists());
}

#[test]
fn test_send_stream_event_bounded_abandons_stalled_channel() {
    let (tx, _rx) = mpsc::channel::<F5StreamEvent>(1);
    let shutdown = AtomicBool::new(false);
    assert!(send_stream_event_bounded(
        &tx,
        F5StreamEvent::Chunk(vec![0.0]),
        &shutdown,
        Duration::from_millis(50),
    ));
    // Channel is now full with an unread receiver; bounded send must time out and return false
    // rather than blocking the shared GPU worker thread forever.
    let t0 = Instant::now();
    assert!(!send_stream_event_bounded(
        &tx,
        F5StreamEvent::Chunk(vec![1.0]),
        &shutdown,
        Duration::from_millis(30),
    ));
    assert!(t0.elapsed() < Duration::from_secs(1));
}

#[test]
fn test_validate_chunk_budget_rejects_excessive_chunks_and_frames() {
    let normal = vec!["你好，这是一个正常测试句子。".to_owned(); 3];
    assert!(validate_chunk_budget(&normal, 300, "参考文本。 ", 1.0).is_ok());

    // Exceeds MAX_F5_CHUNKS_PER_REQUEST
    let many_chunks = vec!["短句。".to_owned(); MAX_F5_CHUNKS_PER_REQUEST + 1];
    assert!(validate_chunk_budget(&many_chunks, 300, "参考文本。 ", 1.0).is_err());

    // Adversarial 1-byte refText with long ref_frames inflating cumulative gen frames
    let inflated = vec!["This is a 24-char piece.".to_owned(); 10];
    assert!(validate_chunk_budget(&inflated, 300, "a", 1.0).is_err());
}
