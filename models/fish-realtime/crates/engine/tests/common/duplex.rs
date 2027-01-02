//! Shared duplex action extractors, mock streaming talker, and multimodal prompt helpers.

#![forbid(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use tensa_fish_realtime::{
    audio_encoder::{feat_extract_output_len, frames_available},
    duplex::{DuplexAction, ServerEvent, TalkerAudioChunk, TalkerStream},
};
use tokio::sync::mpsc;

#[derive(Debug)]
pub struct StartGenInfo {
    pub generation_id: u64,
    pub response_id: String,
    pub caller_audio_16k: Vec<f32>,
    pub cancel: Arc<AtomicBool>,
}

pub fn extract_start_gen(actions: &[DuplexAction]) -> StartGenInfo {
    actions
        .iter()
        .find_map(|a| match a {
            DuplexAction::StartGeneration {
                generation_id,
                response_id,
                caller_audio_16k,
                cancel,
            } => Some(StartGenInfo {
                generation_id: *generation_id,
                response_id: response_id.clone(),
                caller_audio_16k: caller_audio_16k.clone(),
                cancel: Arc::clone(cancel),
            }),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected StartGeneration in {actions:?}"))
}

pub fn talker_chunk(
    generation_id: u64,
    text: Option<&str>,
    samples: usize,
    amp: f32,
    is_sentence_end: bool,
) -> TalkerAudioChunk {
    TalkerAudioChunk {
        generation_id,
        sentence_text: text.map(str::to_owned),
        pcm_24k: vec![amp; samples],
        is_sentence_end,
    }
}

pub fn find_response_done(actions: &[DuplexAction]) -> Option<(&'static str, &str)> {
    actions.iter().find_map(|a| match a {
        DuplexAction::SendEvent(ServerEvent::ResponseDone {
            status,
            heard_transcript,
            ..
        }) => Some((*status, heard_transcript.as_str())),
        _ => None,
    })
}

pub fn assert_response_done(
    actions: &[DuplexAction],
    expected_status: &str,
    expected_transcript: Option<&str>,
) -> String {
    let (status, heard) = find_response_done(actions)
        .unwrap_or_else(|| panic!("expected ResponseDone({expected_status}) in {actions:?}"));
    assert_eq!(status, expected_status);
    if let Some(exp) = expected_transcript {
        assert_eq!(heard, exp);
    }
    heard.to_owned()
}

pub fn has_cancel_generation(actions: &[DuplexAction], gen_id: Option<u64>) -> bool {
    actions.iter().any(|a| match a {
        DuplexAction::CancelGeneration { generation_id } => {
            gen_id.is_none_or(|expected| *generation_id == expected)
        }
        _ => false,
    })
}

pub fn make_multimodal_prompt(clips: &[&[f32]]) -> Vec<u32> {
    let mut prompt = vec![1_u32, 4];
    for (idx, clip) in clips.iter().enumerate() {
        let n_audio = feat_extract_output_len(frames_available(clip.len()));
        prompt.push(48);
        prompt.extend(std::iter::repeat_n(50_u32, n_audio));
        prompt.push(49);
        if idx + 1 < clips.len() {
            prompt.extend_from_slice(&[6, 7]);
        }
    }
    prompt.extend_from_slice(&[2, 1, 5]);
    prompt
}

#[derive(Debug)]
pub struct MockStreamingTalker {
    pub chunks_per_sentence: usize,
    pub samples_per_chunk: usize,
}

impl TalkerStream for MockStreamingTalker {
    fn synthesize_sentence(
        &self,
        generation_id: u64,
        sentence: String,
        _voice: Option<String>,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<TalkerAudioChunk>,
    ) {
        let total = self.chunks_per_sentence;
        let samples = self.samples_per_chunk;
        tokio::spawn(async move {
            for idx in 0..total {
                if cancel.load(Ordering::Acquire) {
                    break;
                }
                let chunk = TalkerAudioChunk {
                    generation_id,
                    sentence_text: (idx == 0).then(|| sentence.clone()),
                    pcm_24k: vec![0.1_f32; samples],
                    is_sentence_end: idx + 1 == total,
                };
                if tx.send(chunk).await.is_err() {
                    break;
                }
                tokio::task::yield_now().await;
            }
        });
    }
}
