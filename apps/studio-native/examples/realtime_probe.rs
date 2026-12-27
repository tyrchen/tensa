//! A probe of `WS /v1/realtime` against a running server: a WAV stands in
//! for the microphone, sent at the pace a microphone delivers it once the
//! session exists, then silence until the reply ends (as a microphone in a
//! quiet room would), and the server's events print as they come; the
//! reply's audio is written as a WAV.
//!
//! ```text
//! cargo run --example realtime_probe -- --wav /tmp/question.wav --out /tmp/reply.wav
//! ```
//!
//! Without `--wav`, the probe only opens the session and hangs up once the
//! models are loaded, which is enough to see them load.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::semicolon_if_nothing_returned,
    reason = "a command-line probe prints what it sees"
)]

use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use futures_util::{SinkExt as _, StreamExt as _};
use tensa_studio_native::{
    api::realtime::{self, ServerEvent},
    audio::mic::{CHUNK, WIRE_RATE},
};
use tokio_tungstenite::tungstenite::Message;

/// The arguments the probe takes.
#[derive(Debug)]
struct Args {
    /// The server's base URL.
    server: String,
    /// The WAV to send, if any.
    wav: Option<PathBuf>,
    /// Where to write the reply.
    out: PathBuf,
    /// The system instructions.
    instructions: String,
}

impl Args {
    /// Reads the arguments after `--`.
    ///
    /// # Errors
    ///
    /// When an argument is unknown or a value is missing.
    fn parse() -> Result<Self, String> {
        let mut args = Self {
            server: "http://127.0.0.1:8420".to_owned(),
            wav: None,
            out: PathBuf::from("/tmp/realtime-reply.wav"),
            instructions: "You are a concise, natural real-time voice assistant running locally \
                           on Tensa. Reply briefly in the caller's language."
                .to_owned(),
        };
        let mut values = std::env::args().skip(1);
        while let Some(name) = values.next() {
            match name.as_str() {
                "--server" => args.server = values.next().ok_or("--server needs a value")?,
                "--wav" => {
                    args.wav = Some(PathBuf::from(values.next().ok_or("--wav needs a value")?))
                }
                "--out" => args.out = PathBuf::from(values.next().ok_or("--out needs a value")?),
                "--instructions" => {
                    args.instructions = values.next().ok_or("--instructions needs a value")?;
                }
                "--" => {}
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        Ok(args)
    }
}

/// Silence, chunk after chunk: what a microphone in a quiet room sends.
#[derive(Debug, Default)]
struct Silence {
    sent: usize,
}

impl Iterator for Silence {
    type Item = Vec<f32>;

    fn next(&mut self) -> Option<Self::Item> {
        // Half an hour of silence is more than any reply needs.
        if self.sent >= 21_000 {
            return None;
        }
        self.sent += 1;
        Some(vec![0.0; CHUNK])
    }
}

/// A WAV as mono floats at its own rate.
#[derive(Debug)]
struct Wav {
    samples: Vec<f32>,
    sample_rate: u32,
}

/// Reads `path` as a WAV and mixes it to mono.
///
/// # Errors
///
/// When the file cannot be read as an integer PCM WAV.
fn read_wav(path: &PathBuf) -> Result<Wav, String> {
    let mut reader = hound::WavReader::open(path).map_err(|error| error.to_string())?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels.max(1));
    let mut samples = Vec::new();
    let mut frame = Vec::with_capacity(channels);
    for sample in reader.samples::<i32>() {
        let sample = sample.map_err(|error| error.to_string())?;
        #[allow(clippy::cast_precision_loss)] // a sample's scale, a power of two
        let scale = 1_i32 << spec.bits_per_sample.saturating_sub(1);
        #[allow(clippy::cast_precision_loss)] // a sample, at most 24 bits
        {
            frame.push(sample as f32 / scale as f32);
        }
        if frame.len() == channels {
            #[allow(clippy::cast_precision_loss)] // a channel count, at most a handful
            let mono = frame.iter().sum::<f32>() / channels as f32;
            samples.push(mono);
            frame.clear();
        }
    }
    Ok(Wav {
        samples,
        sample_rate: spec.sample_rate,
    })
}

/// Linear resampling to 24 kHz, as the microphone stream does.
fn to_wire(wav: &Wav) -> Vec<f32> {
    if wav.sample_rate == WIRE_RATE {
        return wav.samples.clone();
    }
    let step = f64::from(wav.sample_rate) / f64::from(WIRE_RATE);
    let mut out = Vec::new();
    let mut at = 0.0_f64;
    #[allow(clippy::cast_precision_loss)] // a clip's samples: small against f64
    let end = wav.samples.len() as f64;
    while at + step < end {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        // a sample position: a whole count below the length
        let index = at as usize;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            clippy::cast_sign_loss
        )]
        // a sample position as a float, then a 0..1 fraction
        let fraction = (at - index as f64) as f32;
        let before = wav.samples[index];
        let after = wav.samples.get(index + 1).copied().unwrap_or(before);
        out.push(before + (after - before) * fraction);
        at += step;
    }
    out
}

/// The reply's audio, as a 24 kHz mono WAV.
///
/// # Errors
///
/// When the file cannot be written.
fn write_reply(path: &PathBuf, pcm: &[u8]) -> Result<(), String> {
    let mut writer = hound::WavWriter::create(
        path,
        hound::WavSpec {
            channels: 1,
            sample_rate: WIRE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .map_err(|error| error.to_string())?;
    for pair in pcm.as_chunks::<2>().0 {
        writer
            .write_sample(i16::from_le_bytes(*pair))
            .map_err(|error| error.to_string())?;
    }
    writer.finalize().map_err(|error| error.to_string())
}

/// What the server said, in a line.
fn describe(event: &ServerEvent) -> String {
    match event {
        ServerEvent::SessionCreated { model, session_id } => {
            format!("session.created   {model} ({session_id})")
        }
        ServerEvent::SessionUpdated { session_id } => format!("session.updated   {session_id}"),
        ServerEvent::SpeechStarted { audio_start_ms } => {
            format!("speech_started    t={audio_start_ms} ms")
        }
        ServerEvent::SpeechStopped { audio_end_ms } => {
            format!("speech_stopped    t={audio_end_ms} ms")
        }
        ServerEvent::ResponseCreated { response_id } => format!("response.created  {response_id}"),
        ServerEvent::ResponseAudioDelta { delta, .. } => {
            format!("audio.delta       {} B", delta.len() * 3 / 4)
        }
        ServerEvent::ResponseAudioTranscriptDelta { delta, .. } => {
            format!("transcript.delta  {delta}")
        }
        ServerEvent::FunctionCallArgumentsDone {
            name, arguments, ..
        } => {
            format!("function_call     {name} {arguments}")
        }
        ServerEvent::ResponseDone {
            status,
            heard_transcript,
            ..
        } => format!("response.done     {status}  heard: {heard_transcript:?}"),
        ServerEvent::Error(error) => {
            format!(
                "error             {} {}",
                error.error.code, error.error.message
            )
        }
    }
}

/// `WS /v1/realtime` on `server`.
fn ws_url(server: &str) -> String {
    format!(
        "{}/v1/realtime",
        server
            .trim_end_matches('/')
            .replacen("http://", "ws://", 1)
            .replacen("https://", "wss://", 1)
    )
}

/// Seconds since the probe began, as the timeline prints them.
fn elapsed(started: Instant) -> String {
    format!("+{:6.1}s", started.elapsed().as_secs_f64())
}

/// Mono floats as the wire's PCM16, as base64.
fn pcm16_base64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        // a sample scaled to i16, as the wire writes it
        let value = (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    BASE64.encode(bytes)
}

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("realtime probe: {error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), String> {
    let args = Args::parse()?;
    let url = ws_url(&args.server);
    let wav = args.wav.as_ref().map(read_wav).transpose()?;
    let has_wav = wav.is_some();
    let mic = wav.as_ref().map_or_else(Vec::new, to_wire);
    let started = Instant::now();
    println!("connecting to {url}");
    let (socket, _) = tokio_tungstenite::connect_async(url.as_str())
        .await
        .map_err(|error| format!("could not open the socket: {error}"))?;
    let (mut sink, mut stream) = socket.split();
    let update = realtime::session_update(&args.instructions, None);
    sink.send(Message::text(update))
        .await
        .map_err(|error| format!("could not configure the session: {error}"))?;
    println!("session.update sent; the models load before the session is created");

    let mut chunks = mic
        .chunks(CHUNK)
        .map(<[f32]>::to_vec)
        .chain(Silence::default())
        .peekable();
    let mut pace = tokio::time::interval(Duration::from_millis(
        CHUNK as u64 * 1000 / u64::from(WIRE_RATE),
    ));
    pace.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    pace.tick().await;
    let mut session_ready = false;
    let mut sent = 0_usize;
    let mut reply = Vec::<u8>::new();
    let mut transcript = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_mins(15);
    loop {
        tokio::select! {
            _ = pace.tick(), if session_ready && chunks.peek().is_some() => {
                let Some(chunk) = chunks.next() else {
                    continue;
                };
                sink.send(Message::text(realtime::append_audio(&pcm16_base64(&chunk))))
                    .await
                    .map_err(|error| format!("could not send the audio: {error}"))?;
                sent += 1;
            }
            incoming = tokio::time::timeout_at(deadline, stream.next()) => {
                let Some(Some(Ok(message))) = incoming.ok() else {
                    break;
                };
                let Message::Text(text) = message else {
                    continue;
                };
                let Ok(event) = serde_json::from_str::<ServerEvent>(&text) else {
                    println!("{} not understood: {text}", elapsed(started));
                    continue;
                };
                println!("{} {}", elapsed(started), describe(&event));
                match &event {
                    ServerEvent::ResponseAudioDelta { delta, .. } => {
                        if let Ok(pcm) = BASE64.decode(delta) {
                            reply.extend_from_slice(&pcm);
                        }
                    }
                    ServerEvent::ResponseAudioTranscriptDelta { delta, .. } => {
                        transcript.push_str(delta);
                        transcript.push(' ');
                    }
                    ServerEvent::SessionCreated { .. } => {
                        session_ready = true;
                        // Without a clip, the loaded session is all we came for.
                        if !has_wav {
                            break;
                        }
                    }
                    ServerEvent::ResponseDone { .. } => {
                        // The reply to the clip is the one we came for: the
                        // clip has been sent, and some silence after it.
                        if sent * CHUNK > mic.len() {
                            break;
                        }
                    }
                    ServerEvent::Error(_) => break,
                    _ => {}
                }
            }
        }
    }
    let _ = sink.close().await;
    #[allow(clippy::cast_precision_loss)] // counts of samples: small against f64
    let (seconds, clip) = (
        (sent * CHUNK) as f64 / f64::from(WIRE_RATE),
        (mic.len() / CHUNK * CHUNK) as f64 / f64::from(WIRE_RATE),
    );
    println!(
        "sent {sent} chunks ({seconds:.1} s of audio, the clip {clip:.1} s); reply {} B; \
         transcript: {transcript}",
        reply.len()
    );
    if !reply.is_empty() {
        write_reply(&args.out, &reply)?;
        println!("reply written to {}", args.out.display());
    }
    Ok(())
}
