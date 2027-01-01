//! Multimodal CLI commands (`asr`, `tts`, `music`, `video`, `image`, `svg`, `realtime`, `decide`,
//! `embed`) talking to the unified `tensa serve` daemon (`clade:RFC-109`).
#![forbid(unsafe_code)]

mod interactive;
mod media;
mod speech;

pub use interactive::{
    DecideCliOptions, EmbedCliOptions, RealtimeCliOptions, run_decide, run_embed, run_realtime,
};
pub use media::{
    ImageCliOptions, MusicCliOptions, SvgCliOptions, VideoCliOptions, run_image, run_music,
    run_svg, run_video,
};
pub use speech::{AsrCliOptions, TtsCliOptions, run_asr, run_tts};

pub(super) fn trim_base(url: &str) -> &str {
    url.trim_end_matches('/')
}
