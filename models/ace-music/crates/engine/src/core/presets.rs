//! Built-in music & film-score style presets usable across `acemusic compose --preset`,
//! Motif video scoring, and the local Studio `WebUI` (`clade:DES-438`).

use serde::{Deserialize, Serialize};

/// Static definition of a curated built-in musical style preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MusicPreset {
    /// Stable CLI / API identifier (e.g. `"motif-tech"`).
    pub id: &'static str,
    /// English display label.
    pub label: &'static str,
    /// Simplified Chinese display label.
    pub label_zh: &'static str,
    /// Grouping category (`"motif"`, `"pop"`, `"acoustic"`, `"ambient"`).
    pub category: &'static str,
    /// Default natural-language musical caption sent to the model.
    pub caption: &'static str,
    /// Recommended tempo in BPM.
    pub default_bpm: u16,
    /// Recommended duration in seconds.
    pub default_duration_secs: u16,
    /// Whether this preset defaults to instrumental (`[Instrumental]`).
    pub instrumental: bool,
}

/// Owned serializable preset item returned by `GET /api/presets` and `acemusic presets --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PresetItem {
    /// Stable preset identifier.
    pub id: String,
    /// English display label.
    pub label: String,
    /// Simplified Chinese display label.
    pub label_zh: String,
    /// Grouping category.
    pub category: String,
    /// Musical caption prompt.
    pub caption: String,
    /// Recommended tempo in BPM.
    pub default_bpm: u16,
    /// Recommended duration in seconds.
    pub default_duration_secs: u16,
    /// Whether this preset is instrumental by default.
    pub instrumental: bool,
}

impl From<&MusicPreset> for PresetItem {
    fn from(p: &MusicPreset) -> Self {
        Self {
            id: p.id.to_owned(),
            label: p.label.to_owned(),
            label_zh: p.label_zh.to_owned(),
            category: p.category.to_owned(),
            caption: p.caption.to_owned(),
            default_bpm: p.default_bpm,
            default_duration_secs: p.default_duration_secs,
            instrumental: p.instrumental,
        }
    }
}

/// Curated built-in presets covering Motif video scoring, contemporary pop/electronic, acoustic
/// instruments, and ambient focus music.
pub const BUILTIN_PRESETS: &[MusicPreset] = &[
    MusicPreset {
        id: "motif-tech",
        label: "Motif · Tech Explainer",
        label_zh: "Motif · 科技解说配乐",
        category: "motif",
        caption: "Clean modern minimalist electronic underscore with warm muted analog plucks, \
                  subtle pulse bass, gentle felt piano chords, crisp light percussion, spacious \
                  mix designed to sit cleanly underneath voice narration",
        default_bpm: 108,
        default_duration_secs: 90,
        instrumental: true,
    },
    MusicPreset {
        id: "motif-doc",
        label: "Motif · Documentary",
        label_zh: "Motif · 历史纪录片配乐",
        category: "motif",
        caption: "Cinematic documentary chamber score with expressive solo cello, warm bowed \
                  strings, delicate felt piano arpeggios, restrained timpani swells, \
                  contemplative and intelligent atmosphere with clear midrange room for narration",
        default_bpm: 84,
        default_duration_secs: 120,
        instrumental: true,
    },
    MusicPreset {
        id: "motif-cinematic",
        label: "Motif · Cinematic Reveal",
        label_zh: "Motif · 史诗转场与高潮",
        category: "motif",
        caption: "Wide cinematic hybrid orchestral cue building from soft shimmering synth pads \
                  and solo piano into soaring strings, warm French horns, and deep resonant \
                  percussion, triumphant yet refined",
        default_bpm: 96,
        default_duration_secs: 60,
        instrumental: true,
    },
    MusicPreset {
        id: "motif-warm-piano",
        label: "Motif · Intimate Piano",
        label_zh: "Motif · 温暖叙事钢琴",
        category: "motif",
        caption: "Intimate close-miked upright felt piano with gentle harmonic pedal resonance, \
                  subtle warm cello sustain in the low register, calm reflective storytelling \
                  mood, zero harsh transients",
        default_bpm: 76,
        default_duration_secs: 90,
        instrumental: true,
    },
    MusicPreset {
        id: "synthpop-night",
        label: "Midnight Synthpop",
        label_zh: "午夜合成器流行",
        category: "pop",
        caption: "Lush 1980s-inspired modern synthpop with gleaming Juno pads, punchy analog kick \
                  and gated snare, driving arpeggiated bassline, bright nostalgic lead synth \
                  hook, crisp studio polish",
        default_bpm: 118,
        default_duration_secs: 120,
        instrumental: false,
    },
    MusicPreset {
        id: "city-pop",
        label: "Tokyo City Pop",
        label_zh: "东京都会流行",
        category: "pop",
        caption: "Breezy Japanese city pop groove with sparkling Rhodes electric piano, funky \
                  slap bass, crisp clean rhythm guitar strums, warm brass stabs, smooth upbeat \
                  summer night drive vibe",
        default_bpm: 114,
        default_duration_secs: 120,
        instrumental: false,
    },
    MusicPreset {
        id: "lofi-rain",
        label: "Lo-Fi Study Beats",
        label_zh: "Lo-Fi 咖啡馆节拍",
        category: "ambient",
        caption: "Warm dusty lo-fi hip-hop beat with mellow jazz Fender Rhodes seventh chords, \
                  swung boom-bap drums, soft vinyl warmth, rounded sub-bass, relaxed late-night \
                  coding atmosphere",
        default_bpm: 82,
        default_duration_secs: 120,
        instrumental: true,
    },
    MusicPreset {
        id: "ambient-focus",
        label: "Deep Focus Ambient",
        label_zh: "深度专注环境音",
        category: "ambient",
        caption: "Expansive generative ambient soundscape with evolving warm tape-saturated synth \
                  pads, delicate crystalline harmonic bells, deep slow sub-drone, serene \
                  weightless calm for deep work",
        default_bpm: 70,
        default_duration_secs: 180,
        instrumental: true,
    },
    MusicPreset {
        id: "indie-folk",
        label: "Golden Hour Indie Folk",
        label_zh: "日落独立民谣",
        category: "acoustic",
        caption: "Warm acoustic indie folk song with fingerpicked steel-string guitar, soft \
                  brushed snare, upright acoustic bass, gentle mandolin counter-melody, intimate \
                  organic living-room sound",
        default_bpm: 102,
        default_duration_secs: 120,
        instrumental: false,
    },
    MusicPreset {
        id: "jazz-cafe",
        label: "Acoustic Jazz Trio",
        label_zh: "爵士钢琴三重奏",
        category: "acoustic",
        caption: "Intimate acoustic jazz piano trio in a warm wood-paneled club, expressive grand \
                  piano voicings, walking double bass, delicate ride cymbal and brushed snare \
                  swing, natural room ambience",
        default_bpm: 124,
        default_duration_secs: 90,
        instrumental: true,
    },
    MusicPreset {
        id: "guzheng-modern",
        label: "Neo-Chinese Guzheng",
        label_zh: "新中式古筝融合",
        category: "acoustic",
        caption: "Elegant contemporary Chinese fusion blending crisp expressive guzheng plucks \
                  and airy bamboo dizi flute with warm orchestral strings and subtle modern \
                  atmospheric percussion",
        default_bpm: 88,
        default_duration_secs: 120,
        instrumental: true,
    },
    MusicPreset {
        id: "orchestral-epic",
        label: "Symphonic Adventure",
        label_zh: "交响冒险配乐",
        category: "motif",
        caption: "Sweeping symphonic film score with nimble staccato string ostinatos, heroic \
                  brass melody, lyrical woodwind runs, and rich concert-hall percussion dynamics",
        default_bpm: 128,
        default_duration_secs: 90,
        instrumental: true,
    },
];

/// Looks up a built-in preset by its exact identifier (case-insensitive).
#[must_use]
pub fn find_preset(id: &str) -> Option<&'static MusicPreset> {
    BUILTIN_PRESETS
        .iter()
        .find(|p| p.id.eq_ignore_ascii_case(id.trim()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_have_unique_valid_preset_ids() {
        let mut seen = std::collections::HashSet::new();
        for p in BUILTIN_PRESETS {
            assert!(seen.insert(p.id), "duplicate preset id {}", p.id);
            assert_ne!(p.caption, "");
            assert!(p.default_bpm >= 40 && p.default_bpm <= 240);
            assert!(p.default_duration_secs >= 15 && p.default_duration_secs <= 600);
        }
        assert!(find_preset("motif-tech").is_some());
        assert!(find_preset("MOTIF-DOC").is_some());
        assert!(find_preset("nonexistent").is_none());
    }
}
