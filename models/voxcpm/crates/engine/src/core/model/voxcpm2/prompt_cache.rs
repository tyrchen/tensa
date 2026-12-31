use std::borrow::Cow;

use tracing::debug;

use super::{VoicePrompt, VoxCpm2Model};
use crate::core::{
    audio::{clean_reference_audio, resample_mono, trim_silence_vad},
    error::{Result, VoxCpmError},
};

/// Maximum number of encoded voice prompts retained in memory per model instance.
pub(super) const MAX_PROMPT_CACHE_ENTRIES: usize = 8;

#[derive(Debug, Clone, Copy)]
enum PadSide {
    Left,
    Right,
}

#[derive(Debug, Clone)]
pub(super) struct PatchedLatents {
    pub(super) num_patches: usize,
    pub(super) data: Vec<f32>,
}

pub(super) struct EncodedVoicePrompt {
    pub(super) ref_feat: Option<PatchedLatents>,
    pub(super) prompt_feat: Option<PatchedLatents>,
    pub(super) prompt_text: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct AudioFingerprint {
    sample_rate: u32,
    len: usize,
    hash_a: u64,
    hash_b: u64,
}

impl AudioFingerprint {
    pub(super) fn from_pcm(samples: &[f32], sample_rate: u32) -> Self {
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        for &s in samples {
            let bits = u64::from(s.to_bits());
            h1 ^= bits;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_add(bits.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            h2 = h2.rotate_left(27).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
        Self {
            sample_rate,
            len: samples.len(),
            hash_a: h1,
            hash_b: h2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PromptCacheKey {
    pub(super) ref_sig: Option<AudioFingerprint>,
    pub(super) prompt_sig: Option<AudioFingerprint>,
    pub(super) trim_silence_vad: bool,
}

impl PromptCacheKey {
    fn from_prompt(vp: &VoicePrompt) -> Self {
        Self {
            ref_sig: vp
                .ref_audio
                .as_ref()
                .map(|(samples, sr)| AudioFingerprint::from_pcm(samples, *sr)),
            prompt_sig: vp
                .prompt_audio
                .as_ref()
                .map(|(samples, sr)| AudioFingerprint::from_pcm(samples, *sr)),
            trim_silence_vad: vp.trim_silence_vad,
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct CachedAudioLatents {
    pub(super) ref_feat: Option<PatchedLatents>,
    pub(super) prompt_feat: Option<PatchedLatents>,
}

/// Small bounded LRU cache for AudioVAE-encoded reference/prompt audio latents.
#[derive(Debug)]
pub(super) struct PromptCache {
    capacity: usize,
    entries: Vec<(PromptCacheKey, CachedAudioLatents)>,
}

impl PromptCache {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::new(),
        }
    }

    pub(super) fn get(&mut self, key: &PromptCacheKey) -> Option<CachedAudioLatents> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(pos);
        let value = entry.1.clone();
        self.entries.push(entry);
        Some(value)
    }

    pub(super) fn insert(&mut self, key: PromptCacheKey, value: CachedAudioLatents) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        } else if self.entries.len() >= self.capacity {
            self.entries.remove(0);
        }
        self.entries.push((key, value));
    }
}

pub(super) fn resolve_effective_voice_prompt<'a>(
    voice_prompt: Option<&'a VoicePrompt>,
    instruct: Option<&str>,
) -> Option<Cow<'a, VoicePrompt>> {
    let vp = voice_prompt?;
    let has_instruct = instruct.is_some_and(|s| !s.trim().is_empty());
    if !has_instruct || vp.prompt_audio.is_none() {
        return Some(Cow::Borrowed(vp));
    }
    let ref_audio = vp.ref_audio.clone().or_else(|| vp.prompt_audio.clone());
    debug!(
        promoted_from_prompt = vp.ref_audio.is_none(),
        "switching voice prompt to reference-only controllable cloning mode for style `instruct`"
    );
    Some(Cow::Owned(VoicePrompt {
        ref_audio,
        prompt_audio: None,
        prompt_text: None,
        trim_silence_vad: vp.trim_silence_vad,
    }))
}

impl VoxCpm2Model {
    pub(super) fn encode_voice_prompt(
        &self,
        vp: &VoicePrompt,
    ) -> Result<(EncodedVoicePrompt, bool)> {
        let key = PromptCacheKey::from_prompt(vp);
        if let Some(cached) = self.prompt_cache.borrow_mut().get(&key) {
            debug!("reused cached AudioVAE voice prompt latents");
            return Ok((
                EncodedVoicePrompt {
                    ref_feat: cached.ref_feat,
                    prompt_feat: cached.prompt_feat,
                    prompt_text: vp.prompt_text.clone(),
                },
                true,
            ));
        }

        let ref_feat = match &vp.ref_audio {
            Some((samples, sr)) => Some(self.encode_audio_patches(
                samples,
                *sr,
                PadSide::Right,
                vp.trim_silence_vad,
            )?),
            None => None,
        };
        let prompt_feat = match &vp.prompt_audio {
            Some((samples, sr)) => {
                Some(self.encode_audio_patches(samples, *sr, PadSide::Left, vp.trim_silence_vad)?)
            }
            None => None,
        };

        self.prompt_cache.borrow_mut().insert(
            key,
            CachedAudioLatents {
                ref_feat: ref_feat.clone(),
                prompt_feat: prompt_feat.clone(),
            },
        );

        Ok((
            EncodedVoicePrompt {
                ref_feat,
                prompt_feat,
                prompt_text: vp.prompt_text.clone(),
            },
            false,
        ))
    }

    /// Resamples audio to 16 kHz, trims silence, pads to patch boundary, and encodes via
    /// `MetalAudioVae` into [`PatchedLatents`] of logical shape `(num_patches, patch_size,
    /// feat_dim)`.
    fn encode_audio_patches(
        &self,
        samples: &[f32],
        sample_rate: u32,
        pad_side: PadSide,
        trim_vad: bool,
    ) -> Result<PatchedLatents> {
        let encode_sr = self.audio_vae.encode_sample_rate;
        let mut mono = if sample_rate != encode_sr {
            resample_mono(samples, sample_rate, encode_sr)?
        } else {
            samples.to_vec()
        };

        mono = clean_reference_audio(&mono, encode_sr);
        if trim_vad {
            mono = trim_silence_vad(&mono, encode_sr, 200.0, 40.0);
        }
        if mono.is_empty() {
            return Err(VoxCpmError::Audio(
                "reference/prompt audio is empty after preprocessing".into(),
            ));
        }

        let patch_len = self.config.patch_size * self.audio_vae.encode_chunk_size;
        let rem = mono.len() % patch_len;
        if rem != 0 {
            let pad = patch_len - rem;
            match pad_side {
                PadSide::Left => {
                    let mut padded = vec![0.0_f32; pad];
                    padded.extend_from_slice(&mono);
                    mono = padded;
                }
                PadSide::Right => {
                    mono.resize(mono.len() + pad, 0.0);
                }
            }
        }

        let (mut latents, t_prime) = self.audio_vae.encode(&mono)?;
        let num_patches = t_prime / self.config.patch_size;
        if num_patches == 0 {
            return Err(VoxCpmError::Audio(
                "reference/prompt audio too short to form one acoustic patch".into(),
            ));
        }
        let used_elems = num_patches * self.config.patch_size * self.config.feat_dim;
        latents.truncate(used_elems);
        Ok(PatchedLatents {
            num_patches,
            data: latents,
        })
    }
}
