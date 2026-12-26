//! Full-duplex real-time voice agent orchestrator, audio codecs, sentence chunker, and OpenAI
//! Realtime GA protocol types (`clade:RFC-134`).
pub mod audio;
pub mod chunker;
pub mod protocol;
pub mod session;
pub mod talker;

pub use audio::{
    WireAudioFormat, decimate_48k_to_24k, decode_wire_audio, encode_wire_audio_from_24k,
    f32_to_ulaw, resample_linear, ulaw_to_f32, wire_to_16k,
};
pub use chunker::SentenceChunker;
pub use protocol::{ClientEvent, ErrorBody, ServerEvent, SessionUpdatePayload};
pub use session::{DuplexAction, DuplexPhase, DuplexSession};
pub use talker::{PlayoutSynchronizer, TalkerAudioChunk, TalkerStream};
