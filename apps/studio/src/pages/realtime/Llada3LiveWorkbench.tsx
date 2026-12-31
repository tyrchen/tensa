import {
  Activity,
  Cpu,
  Gauge,
  Mic,
  Phone,
  PhoneOff,
  Send,
  Square,
  Upload,
  Volume2,
  Wrench,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { WaveformPlayer } from "../../components/studio/WaveformPlayer";
import { base64ToUint8Array, blobToBase64, decodeAudioFileToWav } from "../../lib/audioUtils";
import type { ModelSnapshot } from "../../runtimeApi";

interface Llada3LiveWorkbenchProps {
  model: ModelSnapshot | undefined;
  onModelActivity: () => void;
}

type DuplexUiState = "disconnected" | "connecting" | "silence" | "listen" | "response" | "backchannel";

interface ChunkTelemetry {
  chunk_index: number;
  aut_ms: number;
  thinker_ms: number;
  talker_ms: number;
  code2wav_ms: number;
  cycle_ms: number;
  frames_emitted: number;
  rtf: number;
}

interface TimelineEntry {
  id: string;
  ts: string;
  kind: "system" | "state" | "text" | "delegation" | "barge_in" | "error";
  label: string;
  detail: string;
}

interface WavChunkSummary {
  chunk_index: number;
  state: string;
  spoken_text: string;
  frames_emitted: number;
  telemetry: ChunkTelemetry;
}

interface WavTestResult {
  model: string;
  precision: string;
  decode_mode: string;
  transcript: string;
  delegations: string[];
  chunks: WavChunkSummary[];
  audio_wav_b64: string;
  sample_rate: number;
  duration_secs: number;
  avg_cycle_ms: number;
  avg_rtf: number;
}

const INPUT_SAMPLE_RATE = 16000;
const CHUNK_SAMPLES_400MS = 6400;

function float32ToBase64(samples: Float32Array): string {
  const bytes = new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength);
  let bin = "";
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode(...bytes.subarray(i, Math.min(i + step, bytes.length)));
  }
  return btoa(bin);
}

function base64ToFloat32(b64: string): Float32Array {
  const bytes = base64ToUint8Array(b64);
  const count = Math.floor(bytes.byteLength / 4);
  const out = new Float32Array(count);
  const view = new DataView(bytes.buffer, bytes.byteOffset, count * 4);
  for (let i = 0; i < count; i += 1) {
    out[i] = view.getFloat32(i * 4, true);
  }
  return out;
}

function resampleLinear(input: Float32Array, srcRate: number, dstRate: number): Float32Array {
  if (srcRate === dstRate || input.length === 0) return input;
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i += 1) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = input[idx] ?? 0;
    const b = input[idx + 1] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

function nowTime(): string {
  return new Date().toLocaleTimeString([], {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function Llada3LiveWorkbench({ model, onModelActivity }: Llada3LiveWorkbenchProps) {
  const [duplexState, setDuplexState] = useState<DuplexUiState>("disconnected");
  const [decodeMode, setDecodeMode] = useState<"ar" | "self_spec">("ar");
  const [language, setLanguage] = useState<string>("auto");
  const [speakers, setSpeakers] = useState<string[]>(["llada_female"]);
  const [selectedSpeaker, setSelectedSpeaker] = useState<string>("llada_female");
  const [systemPrompt, setSystemPrompt] = useState<string>("");
  const [sessionMeta, setSessionMeta] = useState<{ precision?: string; decodeMode?: string } | null>(null);

  const [micLevel, setMicLevel] = useState(0);
  const [liveTranscript, setLiveTranscript] = useState("");
  const [telemetry, setTelemetry] = useState<ChunkTelemetry | null>(null);
  const [pendingDelegations, setPendingDelegations] = useState<string[]>([]);
  const [delegationReply, setDelegationReply] = useState("");
  const [timeline, setTimeline] = useState<TimelineEntry[]>([]);

  // One-shot WAV full-duplex test state
  const [wavBusy, setWavBusy] = useState(false);
  const [wavError, setWavError] = useState<string | null>(null);
  const [wavResult, setWavResult] = useState<WavTestResult | null>(null);
  const [wavAudioUrl, setWavAudioUrl] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const captureCtxRef = useRef<AudioContext | null>(null);
  const playbackCtxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const procRef = useRef<AudioNode | null>(null);
  const workletUrlRef = useRef<string | null>(null);
  const pcmQueueRef = useRef<Float32Array>(new Float32Array(0));
  const nextPlayTimeRef = useRef<number>(0);
  const activeEpochRef = useRef<number>(1);
  const activeSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());

  const appendEvent = useCallback(
    (kind: TimelineEntry["kind"], label: string, detail: string) => {
      setTimeline((prev) => [
        {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          ts: nowTime(),
          kind,
          label,
          detail,
        },
        ...prev.slice(0, 79),
      ]);
    },
    [],
  );

  const flushPlaybackQueue = useCallback(() => {
    for (const src of activeSourcesRef.current) {
      try {
        src.stop();
      } catch {
        // ignore already stopped source
      }
      src.disconnect();
    }
    activeSourcesRef.current.clear();
    if (playbackCtxRef.current) {
      nextPlayTimeRef.current = playbackCtxRef.current.currentTime;
    } else {
      nextPlayTimeRef.current = 0;
    }
  }, []);

  const stopCall = useCallback(() => {
    flushPlaybackQueue();
    if (procRef.current) {
      procRef.current.disconnect();
      procRef.current = null;
    }
    if (workletUrlRef.current) {
      URL.revokeObjectURL(workletUrlRef.current);
      workletUrlRef.current = null;
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (captureCtxRef.current) {
      void captureCtxRef.current.close().catch(() => {});
      captureCtxRef.current = null;
    }
    if (playbackCtxRef.current) {
      void playbackCtxRef.current.close().catch(() => {});
      playbackCtxRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    pcmQueueRef.current = new Float32Array(0);
    setMicLevel(0);
    setDuplexState("disconnected");
  }, [flushPlaybackQueue]);

  useEffect(() => {
    return () => {
      stopCall();
    };
  }, [stopCall]);

  useEffect(() => {
    return () => {
      if (wavAudioUrl) URL.revokeObjectURL(wavAudioUrl);
    };
  }, [wavAudioUrl]);

  const scheduleAudioFrame = useCallback(
    (b64: string, sampleRate: number, epoch: number) => {
      if (epoch < activeEpochRef.current) return;
      activeEpochRef.current = epoch;
      const ctx = playbackCtxRef.current;
      if (!ctx) return;
      if (ctx.state === "suspended") {
        void ctx.resume().catch(() => {});
      }
      const samples = base64ToFloat32(b64);
      if (samples.length === 0) return;
      const buf = ctx.createBuffer(1, samples.length, sampleRate || 24000);
      buf.getChannelData(0).set(samples);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      const startAt = Math.max(ctx.currentTime + 0.015, nextPlayTimeRef.current);
      nextPlayTimeRef.current = startAt + buf.duration;
      activeSourcesRef.current.add(src);
      src.onended = () => {
        activeSourcesRef.current.delete(src);
      };
      try {
        src.start(startAt);
      } catch {
        activeSourcesRef.current.delete(src);
      }
    },
    [],
  );

  const startCall = useCallback(async () => {
    if (duplexState !== "disconnected") return;
    setDuplexState("connecting");
    setLiveTranscript("");
    setPendingDelegations([]);
    setTelemetry(null);
    appendEvent("system", "Connecting", "Opening WS /v1/realtime/llada3 (16 kHz / 400 ms chunks)...");

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      streamRef.current = stream;

      const capCtx = new AudioContext();
      captureCtxRef.current = capCtx;
      const playCtx = new AudioContext({ sampleRate: 24000 });
      playbackCtxRef.current = playCtx;
      nextPlayTimeRef.current = playCtx.currentTime;
      activeEpochRef.current = 1;
      pcmQueueRef.current = new Float32Array(0);

      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${proto}//${window.location.host}/v1/realtime/llada3`);
      wsRef.current = ws;

      ws.onopen = () => {
        ws.send(
          JSON.stringify({
            type: "configure",
            decode_mode: decodeMode,
            speaker: selectedSpeaker,
            language: language === "auto" ? null : language,
            system_prompt: systemPrompt.trim() ? systemPrompt : null,
          }),
        );
        onModelActivity();
      };

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(String(evt.data));
          switch (msg.type) {
            case "session_ready":
              setDuplexState("silence");
              setSessionMeta({ precision: msg.precision, decodeMode: msg.decode_mode });
              if (Array.isArray(msg.speakers) && msg.speakers.length > 0) {
                setSpeakers(msg.speakers);
              }
              if (msg.default_system_prompt && !systemPrompt) {
                setSystemPrompt(msg.default_system_prompt);
              }
              appendEvent(
                "system",
                "Session Ready",
                `${msg.model} · ${msg.precision} · ${msg.decode_mode} (${msg.sample_rate_in}Hz → ${msg.sample_rate_out}Hz)`,
              );
              break;
            case "state_changed": {
              const next = String(msg.to ?? "silence").toLowerCase();
              if (next === "listen" || next === "response" || next === "backchannel" || next === "silence") {
                setDuplexState(next);
              }
              appendEvent("state", "State", `${msg.from} → ${msg.to}`);
              break;
            }
            case "text_delta":
              if (msg.spoken_text) {
                setLiveTranscript((prev) => `${prev}${msg.spoken_text}`);
                appendEvent("text", "Thinker", String(msg.spoken_text));
              }
              break;
            case "audio_frame":
              scheduleAudioFrame(
                String(msg.pcm_f32_b64 ?? ""),
                Number(msg.sample_rate ?? 24000),
                Number(msg.utterance_epoch ?? 1),
              );
              break;
            case "barge_in_cancelled":
              activeEpochRef.current = Number(msg.new_epoch ?? activeEpochRef.current + 1);
              flushPlaybackQueue();
              appendEvent(
                "barge_in",
                "Barge-In Cancelled",
                `epoch ${msg.cancelled_epoch} → ${msg.new_epoch}`,
              );
              break;
            case "delegation_call":
              if (msg.payload) {
                setPendingDelegations((prev) => [String(msg.payload), ...prev.slice(0, 9)]);
                appendEvent("delegation", "Delegation", String(msg.payload));
              }
              break;
            case "telemetry":
              setTelemetry(msg as ChunkTelemetry);
              break;
            case "error":
              appendEvent("error", "Error", String(msg.message ?? "unknown error"));
              break;
            default:
              break;
          }
        } catch {
          // ignore malformed WS frame
        }
      };

      ws.onerror = () => {
        appendEvent("error", "WebSocket Error", "Connection to /v1/realtime/llada3 failed");
        stopCall();
      };

      ws.onclose = () => {
        appendEvent("system", "Disconnected", "LLaDA3.0-Live full-duplex session closed");
        stopCall();
      };

      const source = capCtx.createMediaStreamSource(stream);
      const handleCapturedPcm = (input: Float32Array) => {
        let sumSq = 0;
        for (let i = 0; i < input.length; i += 1) {
          sumSq += input[i] * input[i];
        }
        setMicLevel(Math.min(1, Math.sqrt(sumSq / Math.max(1, input.length)) * 6));

        if (ws.readyState !== WebSocket.OPEN) return;
        const resampled = resampleLinear(input, capCtx.sampleRate, INPUT_SAMPLE_RATE);
        const prev = pcmQueueRef.current;
        const merged = new Float32Array(prev.length + resampled.length);
        merged.set(prev, 0);
        merged.set(resampled, prev.length);

        let offset = 0;
        while (merged.length - offset >= CHUNK_SAMPLES_400MS) {
          const chunk = merged.subarray(offset, offset + CHUNK_SAMPLES_400MS);
          ws.send(
            JSON.stringify({
              type: "audio_chunk",
              pcm_f32_b64: float32ToBase64(chunk),
            }),
          );
          offset += CHUNK_SAMPLES_400MS;
        }
        pcmQueueRef.current = merged.slice(offset);
      };

      let attachedWorklet = false;
      if (typeof AudioWorkletNode !== "undefined" && capCtx.audioWorklet) {
        try {
          const processorCode = `
            class Llada3PcmCaptureProcessor extends AudioWorkletProcessor {
              process(inputs) {
                const input = inputs[0];
                if (input && input[0] && input[0].length > 0) {
                  const copy = new Float32Array(input[0]);
                  this.port.postMessage(copy, [copy.buffer]);
                }
                return true;
              }
            }
            registerProcessor("llada3-pcm-capture", Llada3PcmCaptureProcessor);
          `;
          const blob = new Blob([processorCode], { type: "application/javascript" });
          const blobUrl = URL.createObjectURL(blob);
          workletUrlRef.current = blobUrl;
          await capCtx.audioWorklet.addModule(blobUrl);
          const workletNode = new AudioWorkletNode(capCtx, "llada3-pcm-capture", {
            numberOfInputs: 1,
            numberOfOutputs: 1,
            channelCount: 1,
          });
          workletNode.port.onmessage = (ev: MessageEvent<Float32Array>) => {
            if (ev.data instanceof Float32Array) {
              handleCapturedPcm(ev.data);
            }
          };
          const silentGain = capCtx.createGain();
          silentGain.gain.value = 0;
          source.connect(workletNode);
          workletNode.connect(silentGain);
          silentGain.connect(capCtx.destination);
          procRef.current = workletNode;
          attachedWorklet = true;
        } catch {
          if (workletUrlRef.current) {
            URL.revokeObjectURL(workletUrlRef.current);
            workletUrlRef.current = null;
          }
        }
      }

      if (!attachedWorklet) {
        const proc = capCtx.createScriptProcessor(4096, 1, 1);
        procRef.current = proc;
        proc.onaudioprocess = (ev) => {
          handleCapturedPcm(ev.inputBuffer.getChannelData(0));
        };
        source.connect(proc);
        proc.connect(capCtx.destination);
      }
    } catch (err) {
      appendEvent("error", "Mic / Connection Failed", String(err));
      stopCall();
    }
  }, [
    appendEvent,
    decodeMode,
    duplexState,
    flushPlaybackQueue,
    language,
    onModelActivity,
    scheduleAudioFrame,
    selectedSpeaker,
    stopCall,
    systemPrompt,
  ]);

  const sendBargeIn = useCallback(() => {
    activeEpochRef.current += 1;
    flushPlaybackQueue();
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "barge_in" }));
    }
  }, [flushPlaybackQueue]);

  const sendDelegationFeedback = useCallback(() => {
    const trimmed = delegationReply.trim();
    if (!trimmed || wsRef.current?.readyState !== WebSocket.OPEN) return;
    wsRef.current.send(JSON.stringify({ type: "delegation_feedback", text: trimmed }));
    appendEvent("delegation", "Feedback Sent", trimmed);
    setDelegationReply("");
  }, [appendEvent, delegationReply]);

  const handleWavUpload = useCallback(
    async (file: File) => {
      setWavBusy(true);
      setWavError(null);
      setWavResult(null);
      if (wavAudioUrl) {
        URL.revokeObjectURL(wavAudioUrl);
        setWavAudioUrl(null);
      }
      try {
        // Normalize any browser-supported audio file (WAV/MP3/M4A/WebM) to 16-bit mono WAV
        const { base64 } = await decodeAudioFileToWav(file).catch(async () => ({
          base64: await blobToBase64(file),
        }));
        const resp = await fetch("/v1/realtime/llada3/wav", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            wav_b64: base64,
            decode_mode: decodeMode,
            speaker: selectedSpeaker,
            language: language === "auto" ? null : language,
            system_prompt: systemPrompt.trim() ? systemPrompt : null,
            tail_chunks: 16,
          }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.message ?? data.error ?? `HTTP ${resp.status}`);
        }
        const parsed = data as WavTestResult;
        setWavResult(parsed);
        if (parsed.audio_wav_b64 && parsed.duration_secs > 0) {
          const wavBytes = base64ToUint8Array(parsed.audio_wav_b64);
          const blob = new Blob([wavBytes.buffer as ArrayBuffer], { type: "audio/wav" });
          setWavAudioUrl(URL.createObjectURL(blob));
        }
        onModelActivity();
      } catch (err) {
        setWavError(String(err));
      } finally {
        setWavBusy(false);
      }
    },
    [decodeMode, language, onModelActivity, selectedSpeaker, systemPrompt, wavAudioUrl],
  );

  const badgeTone =
    duplexState === "listen"
      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30"
      : duplexState === "response" || duplexState === "backchannel"
        ? "bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30"
        : duplexState === "silence"
          ? "bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/30"
          : "bg-black/5 text-black/60 dark:bg-white/10 dark:text-white/60 border-black/10 dark:border-white/10";

  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col gap-5">
      {/* Model residency + runtime metadata */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-xl border border-black/10 bg-black/[0.02] p-3.5 dark:border-white/10 dark:bg-white/[0.03]">
          <div className="flex items-center gap-1.5 text-xs font-medium opacity-60">
            <Cpu className="h-3.5 w-3.5" />
            <span>Unified S2S Engine</span>
          </div>
          <div className="mt-1 flex items-center justify-between gap-2">
            <span className="truncate text-sm font-semibold">
              {model?.descriptor.id ?? "llada3-live"}
            </span>
            <span
              className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                model?.state === "ready"
                  ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                  : model
                    ? "bg-black/8 text-black/70 dark:bg-white/10 dark:text-white/70"
                    : "bg-red-500/15 text-red-700 dark:text-red-300"
              }`}
            >
              {model?.state ?? "not configured"}
            </span>
          </div>
        </div>

        <div className="rounded-xl border border-black/10 bg-black/[0.02] p-3.5 dark:border-white/10 dark:bg-white/[0.03]">
          <div className="flex items-center gap-1.5 text-xs font-medium opacity-60">
            <Activity className="h-3.5 w-3.5" />
            <span>Duplex State</span>
          </div>
          <div className="mt-1 flex items-center justify-between gap-2">
            <span className="text-sm font-semibold">400 ms Tick · 16→24 kHz</span>
            <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${badgeTone}`}>
              {duplexState.toUpperCase()}
            </span>
          </div>
        </div>

        <div className="rounded-xl border border-black/10 bg-black/[0.02] p-3.5 dark:border-white/10 dark:bg-white/[0.03]">
          <div className="flex items-center gap-1.5 text-xs font-medium opacity-60">
            <Gauge className="h-3.5 w-3.5" />
            <span>Live Latency / RTF</span>
          </div>
          <div className="mt-1 flex items-center justify-between gap-2">
            <span className="font-mono text-sm font-semibold">
              {telemetry ? `${telemetry.cycle_ms.toFixed(1)} ms` : sessionMeta?.precision ?? "MixedQ4Q8"}
            </span>
            <span className="font-mono text-xs opacity-70">
              {telemetry ? `RTF ${telemetry.rtf.toFixed(3)}×` : decodeMode === "ar" ? "Causal AR" : "BiKDA Self-Spec"}
            </span>
          </div>
        </div>
      </div>

      {/* Live Full-Duplex Call Controls */}
      <div className="rounded-2xl border border-black/10 bg-black/[0.02] p-5 dark:border-white/10 dark:bg-white/[0.03]">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            {duplexState === "disconnected" ? (
              <button
                type="button"
                onClick={() => void startCall()}
                className="inline-flex items-center gap-2 rounded-xl bg-[#d97757] px-4 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-[#c56747]"
              >
                <Phone className="h-4 w-4" />
                <span>Start LLaDA3.0-Live Call</span>
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={stopCall}
                  className="inline-flex items-center gap-2 rounded-xl bg-red-600 px-4 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-red-700"
                >
                  <PhoneOff className="h-4 w-4" />
                  <span>Hang Up</span>
                </button>
                <button
                  type="button"
                  onClick={sendBargeIn}
                  className="inline-flex items-center gap-2 rounded-xl border border-black/15 px-3.5 py-2.5 text-sm font-medium transition hover:bg-black/5 dark:border-white/15 dark:hover:bg-white/10"
                >
                  <Square className="h-3.5 w-3.5" />
                  <span>Barge-In Interrupt</span>
                </button>
              </>
            )}
          </div>

          <div className="flex items-center gap-2.5">
            <Mic className="h-4 w-4 opacity-60" />
            <div className="h-2.5 w-36 overflow-hidden rounded-full bg-black/10 dark:bg-white/10">
              <div
                className="h-full rounded-full bg-emerald-500 transition-all duration-75"
                style={{ width: `${Math.round(micLevel * 100)}%` }}
              />
            </div>
          </div>
        </div>

        {/* Session Options */}
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div>
            <label className="block text-xs font-medium opacity-65">Thinker Decode Mode</label>
            <select
              value={decodeMode}
              onChange={(e) => setDecodeMode(e.target.value as "ar" | "self_spec")}
              disabled={duplexState !== "disconnected"}
              className="mt-1 w-full rounded-xl border border-black/15 bg-white px-3 py-2 text-xs focus:border-[#d97757] focus:outline-none disabled:opacity-60 dark:border-white/15 dark:bg-black/30"
            >
              <option value="ar">Causal AR (Recommended on Metal)</option>
              <option value="self_spec">BiKDA Self-Speculative</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium opacity-65">Talker Speaker</label>
            <select
              value={selectedSpeaker}
              onChange={(e) => setSelectedSpeaker(e.target.value)}
              disabled={duplexState !== "disconnected"}
              className="mt-1 w-full rounded-xl border border-black/15 bg-white px-3 py-2 text-xs focus:border-[#d97757] focus:outline-none disabled:opacity-60 dark:border-white/15 dark:bg-black/30"
            >
              {speakers.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium opacity-65">Talker Language Hint</label>
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              disabled={duplexState !== "disconnected"}
              className="mt-1 w-full rounded-xl border border-black/15 bg-white px-3 py-2 text-xs focus:border-[#d97757] focus:outline-none disabled:opacity-60 dark:border-white/15 dark:bg-black/30"
            >
              <option value="auto">Auto (Bilingual ZH/EN)</option>
              <option value="chinese">Chinese</option>
              <option value="english">English</option>
            </select>
          </div>
        </div>

        <div className="mt-3">
          <label className="block text-xs font-medium opacity-65">
            System Prompt (leave blank for checkpoint default + Beijing date)
          </label>
          <textarea
            value={systemPrompt}
            onChange={(e) => setSystemPrompt(e.target.value)}
            disabled={duplexState !== "disconnected"}
            rows={2}
            placeholder="Default LLaDA-Live bilingual full-duplex system prompt..."
            className="mt-1 w-full rounded-xl border border-black/10 bg-white/80 px-3 py-2 text-xs outline-none focus:border-[#d97757] disabled:opacity-60 dark:border-white/10 dark:bg-black/30"
          />
        </div>

        {/* Per-stage Metal/CUDA Telemetry Strip */}
        {telemetry && (
          <div className="mt-3 grid grid-cols-2 gap-2 rounded-xl border border-black/10 bg-white/60 p-2.5 font-mono text-[11px] sm:grid-cols-5 dark:border-white/10 dark:bg-black/25">
            <div>
              <span className="opacity-55">AuT:</span> {telemetry.aut_ms.toFixed(1)} ms
            </div>
            <div>
              <span className="opacity-55">Thinker:</span> {telemetry.thinker_ms.toFixed(1)} ms
            </div>
            <div>
              <span className="opacity-55">Talker+MTP:</span> {telemetry.talker_ms.toFixed(1)} ms
            </div>
            <div>
              <span className="opacity-55">Code2Wav:</span> {telemetry.code2wav_ms.toFixed(1)} ms
            </div>
            <div>
              <span className="opacity-55">Frames:</span> {telemetry.frames_emitted}
            </div>
          </div>
        )}

        {liveTranscript && (
          <div className="mt-3 flex items-start gap-2.5 rounded-xl border border-amber-500/25 bg-amber-500/10 p-3 text-sm">
            <Volume2 className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
            <div className="whitespace-pre-wrap">{liveTranscript}</div>
          </div>
        )}

        {/* Live Async Delegation Feedback Injection */}
        {(pendingDelegations.length > 0 || duplexState !== "disconnected") && (
          <div className="mt-3 rounded-xl border border-sky-500/20 bg-sky-500/5 p-3">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-sky-700 dark:text-sky-300">
              <Wrench className="h-3.5 w-3.5" />
              <span>Async Tool Delegation Channel</span>
            </div>
            {pendingDelegations.length > 0 && (
              <div className="mt-2 space-y-1">
                {pendingDelegations.map((d, i) => (
                  <div
                    key={`${i}-${d.slice(0, 16)}`}
                    className="rounded-lg bg-white/70 px-2.5 py-1.5 font-mono text-xs dark:bg-black/30"
                  >
                    &lt;delegation&gt;{d}&lt;/delegation&gt;
                  </div>
                ))}
              </div>
            )}
            <div className="mt-2 flex gap-2">
              <input
                type="text"
                value={delegationReply}
                onChange={(e) => setDelegationReply(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") sendDelegationFeedback();
                }}
                placeholder="Inject tool/background result into live session..."
                className="flex-1 rounded-lg border border-black/15 bg-white/85 px-2.5 py-1.5 text-xs outline-none focus:border-[#d97757] dark:border-white/15 dark:bg-black/30"
              />
              <button
                type="button"
                onClick={sendDelegationFeedback}
                disabled={!delegationReply.trim() || duplexState === "disconnected"}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#d97757] px-3 py-1.5 text-xs font-medium text-white disabled:opacity-40"
              >
                <Send className="h-3 w-3" />
                <span>Inject</span>
              </button>
            </div>
          </div>
        )}
      </div>

      {/* One-Shot Audio File -> Full-Duplex Speech-to-Speech Test (POST /v1/realtime/llada3/wav) */}
      <div className="rounded-2xl border border-black/10 bg-black/[0.02] p-5 dark:border-white/10 dark:bg-white/[0.03]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold">
              Speech-to-Speech Clip Test (Audio → Thinker → Talker → 24 kHz Code2Wav)
            </h2>
            <p className="mt-0.5 text-xs opacity-60">
              Upload any WAV/MP3/M4A voice clip to run a complete 400 ms streaming cycle without a microphone.
            </p>
          </div>
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-black/15 px-3.5 py-2 text-xs font-medium transition hover:bg-black/5 dark:border-white/15 dark:hover:bg-white/10">
            <Upload className="h-3.5 w-3.5" />
            <span>{wavBusy ? "Running LLaDA3.0-Live..." : "Upload Audio Clip"}</span>
            <input
              type="file"
              accept="audio/*,.wav"
              disabled={wavBusy}
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleWavUpload(file);
                e.target.value = "";
              }}
            />
          </label>
        </div>

        {wavError && (
          <div className="mt-3 rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-700 dark:text-red-300">
            {wavError}
          </div>
        )}

        {wavResult && (
          <div className="mt-4 space-y-3">
            {wavAudioUrl && <WaveformPlayer src={wavAudioUrl} height={68} />}

            <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/10 p-3 text-sm">
              <div className="whitespace-pre-wrap">{wavResult.transcript || "(silent response)"}</div>
              <div className="mt-1.5 font-mono text-[11px] opacity-65">
                {wavResult.model} · {wavResult.precision} · {wavResult.decode_mode} ·{" "}
                {wavResult.duration_secs.toFixed(2)}s @ {wavResult.sample_rate} Hz · avg{" "}
                {wavResult.avg_cycle_ms.toFixed(1)} ms/chunk (RTF {wavResult.avg_rtf.toFixed(3)}×)
              </div>
            </div>

            {wavResult.delegations.length > 0 && (
              <div className="rounded-xl border border-sky-500/25 bg-sky-500/10 p-3 text-xs">
                <div className="mb-1 flex items-center gap-1.5 font-medium">
                  <Wrench className="h-3.5 w-3.5" />
                  <span>Delegations</span>
                </div>
                {wavResult.delegations.map((d, i) => (
                  <div key={i} className="font-mono">
                    {d}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Live Duplex Event Timeline */}
      <div className="rounded-2xl border border-black/10 bg-black/[0.02] p-5 dark:border-white/10 dark:bg-white/[0.03]">
        <h2 className="text-sm font-semibold">Full-Duplex Event Timeline</h2>
        {timeline.length === 0 ? (
          <p className="mt-2 text-xs opacity-55">
            Start a call to inspect live 400 ms state transitions, Thinker text deltas, barge-in epoch
            cancellations, and async delegations.
          </p>
        ) : (
          <div className="mt-3 space-y-1.5">
            {timeline.map((item) => (
              <div
                key={item.id}
                className="flex items-baseline justify-between gap-3 rounded-lg border border-black/5 bg-white/60 px-3 py-1.5 text-xs dark:border-white/5 dark:bg-black/20"
              >
                <div className="min-w-0">
                  <span className="font-semibold">{item.label}</span>
                  <span className="ml-2 opacity-75">{item.detail}</span>
                </div>
                <span className="shrink-0 font-mono text-[11px] opacity-45">{item.ts}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
