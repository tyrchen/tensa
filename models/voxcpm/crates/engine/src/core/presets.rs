//! Built-in Voice Design presets shared between CLI (`--preset`) and WebUI (bilingual EN / zh-CN).

use serde::Serialize;

/// Curated VoxCPM2 natural-language Voice Design preset with English & Simplified Chinese metadata.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VoicePreset {
    /// Stable preset identifier (used by `--preset <id>` and WebUI).
    pub id: &'static str,
    /// English display label.
    pub label: &'static str,
    /// Simplified Chinese display label.
    pub label_zh: &'static str,
    /// English category tag.
    pub category: &'static str,
    /// Simplified Chinese category tag.
    pub category_zh: &'static str,
    /// Natural-language style instruction passed to VoxCPM2 as `(instruct)text`.
    pub instruct: &'static str,
    /// Suggested English sample sentence for quick previewing.
    pub sample_text: &'static str,
    /// Suggested Simplified Chinese sample sentence for quick previewing.
    pub sample_text_zh: &'static str,
}

/// Built-in presets curated for bilingual English / Simplified Chinese studio output.
pub const BUILTIN_PRESETS: &[VoicePreset] = &[
    VoicePreset {
        id: "podcast-male",
        label: "Tech Podcast Host (Male)",
        label_zh: "科技播客男声",
        category: "Podcast",
        category_zh: "播客",
        instruct: "warm deep male voice, calm conversational studio podcast tone, clear \
                   articulation",
        sample_text: "Welcome back to the engineering podcast. Today we're diving into native \
                      Apple Silicon MLX speech synthesis built in pure Rust.",
        sample_text_zh: "欢迎收听本期技术播客。今天我们来聊聊如何用纯 Rust 和 Apple MLX \
                         打造极速本地语音合成工具。",
    },
    VoicePreset {
        id: "podcast-female",
        label: "Studio Host (Female)",
        label_zh: "演播室女声主持",
        category: "Podcast",
        category_zh: "播客",
        instruct: "warm friendly young female voice, natural studio podcast cadence, articulate \
                   and engaging",
        sample_text: "Hello everyone! Welcome back to the show. Today we're testing native 48 \
                      kilohertz streaming audio directly on a Mac.",
        sample_text_zh: "大家好！欢迎回到我们的节目。今天我们直接在 Mac 上体验原生 48kHz \
                         低延迟流式语音合成。",
    },
    VoicePreset {
        id: "news-anchor",
        label: "Broadcast News Anchor",
        label_zh: "新闻联播播音腔",
        category: "Broadcast",
        category_zh: "新闻播报",
        instruct: "authoritative broadcast news anchor voice, crisp diction, steady professional \
                   pace",
        sample_text: "Good evening. In technology news today, open-source on-device speech models \
                      now run at nearly three times real-time speed on Apple Silicon.",
        sample_text_zh: "各位观众晚上好，下面播报今日科技简讯：\
                         开源端侧语音模型在统一内存架构上已实现近三倍实时推理速度。",
    },
    VoicePreset {
        id: "storyteller",
        label: "Bedtime Storyteller",
        label_zh: "温柔睡前讲故事",
        category: "Narration",
        category_zh: "旁白朗读",
        instruct: "gentle soothing storyteller voice, slightly slower pace, warm expressive \
                   intonation",
        sample_text: "Night had fallen softly over the quiet valley, and starlight drifted \
                      through the window like an old and gentle memory.",
        sample_text_zh: "夜深了，窗外的星光静静洒在书桌上。远处的风轻轻拂过树梢，\
                         带来一段古老而温柔的故事。",
    },
    VoicePreset {
        id: "energetic-host",
        label: "Energetic Creator",
        label_zh: "活力解说 / 视频博主",
        category: "Conversational",
        category_zh: "口语解说",
        instruct: "bright energetic cheerful voice, slightly faster upbeat pace, lively expression",
        sample_text: "This is awesome! Under three hundred milliseconds to first audio, streaming \
                      studio-grade 48 kilohertz speech completely offline!",
        sample_text_zh: "太酷了！不到三百毫秒的首包延迟，完全离线就在本地 Mac 上实时流式生成 \
                         48kHz 录音棚级人声！",
    },
    VoicePreset {
        id: "whisper-calm",
        label: "Soft Whisper / ASMR",
        label_zh: "轻柔耳语 / 助眠",
        category: "Expressive",
        category_zh: "情绪表现",
        instruct: "soft intimate low-volume whispering voice, gentle breathy calm tone, slow pace",
        sample_text: "Take a slow, deep breath and let your shoulders relax. Everything is quiet, \
                      calm, and unhurried.",
        sample_text_zh: "放松一下，深呼吸。安静下来，听着这轻柔的声音慢慢平静心情。",
    },
    VoicePreset {
        id: "tech-explainer",
        label: "Bilingual Tech Explainer",
        label_zh: "双语技术讲师",
        category: "Education",
        category_zh: "知识讲解",
        instruct: "clear knowledgeable male lecturer voice, measured informative pace, natural \
                   English and Chinese fluency",
        sample_text: "In Rust, the borrow checker guarantees memory safety at compile time \
                      without needing a runtime garbage collector.",
        sample_text_zh: "在 Rust 的所有权系统里，borrow checker \
                         会在编译期保证内存安全，完全不需要运行时垃圾回收。",
    },
    VoicePreset {
        id: "customer-assistant",
        label: "Polite Voice Assistant",
        label_zh: "礼貌智能语音助手",
        category: "Assistant",
        category_zh: "语音助手",
        instruct: "clear polite helpful female assistant voice, neutral pleasant tone, crisp \
                   pronunciation",
        sample_text: "All set! I've scheduled your team sync for tomorrow at ten a.m. Is there \
                      anything else I can help you with?",
        sample_text_zh: "好的，已经为您安排好明天上午十点的会议提醒。还有其他我可以帮您的吗？",
    },
];

/// Look up a built-in preset by its exact `id` (case-insensitive).
#[must_use]
pub fn find_preset(id: &str) -> Option<&'static VoicePreset> {
    BUILTIN_PRESETS
        .iter()
        .find(|p| p.id.eq_ignore_ascii_case(id.trim()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_find_builtin_preset() {
        let p = find_preset("podcast-male").expect("preset exists");
        assert_eq!(p.id, "podcast-male");
        assert!(!p.label_zh.is_empty());
        assert!(!p.sample_text_zh.is_empty());
        assert!(find_preset("PODCAST-FEMALE").is_some());
        assert!(find_preset("nonexistent").is_none());
    }
}
