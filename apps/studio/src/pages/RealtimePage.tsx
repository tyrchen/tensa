import {
  Activity,
  Brain,
  Cpu,
  Mic,
  Phone,
  PhoneOff,
  Radio,
  Square,
  Upload,
  Volume2,
  Wrench,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import type { ModelSnapshot } from "../runtimeApi";
import { Llada3LiveWorkbench } from "./realtime/Llada3LiveWorkbench";

interface RealtimePageProps {
  models: ModelSnapshot[];
  onModelActivity: () => void;
}

type RealtimeEngine = "llada3-live" | "fish-trio";

type CallState = "disconnected" | "connecting" | "idle" | "user_speaking" | "assistant_speaking";

interface TimelineItem {
  id: string;
  ts: string;
  kind: "system" | "user" | "assistant" | "tool" | "error";
  label: string;
  detail: string;
}

interface AudioChatResult {
  model: string;
  content: string;
  reasoning_content: string;
  tool_calls: Array<{ name: string; arguments: unknown }>;
  generated_tokens: number;
}

function pcm16ToBase64(f32: Float32Array): string {
  const bytes = new Uint8Array(f32.length * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < f32.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, f32[i]));
    view.setInt16(i * 2, Math.round(clamped * 32767), true);
  }
  let bin = "";
  for (let i = 0; i < bytes.length; i += 1) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin);
}

function base64ToPcm16Float(b64: string): Float32Array {
  const bin = atob(b64);
  const len = Math.floor(bin.length / 2);
  const out = new Float32Array(len);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    bytes[i] = bin.charCodeAt(i);
  }
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < len; i += 1) {
    out[i] = view.getInt16(i * 2, true) / 32768;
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

export function RealtimePage({ models, onModelActivity }: RealtimePageProps) {
  const [callState, setCallState] = useState<CallState>("disconnected");
  const [instructions, setInstructions] = useState(
    "You are a concise, natural real-time voice assistant running locally on Tensa. Reply briefly in the caller's language.",
  );
  const [savedVoices, setSavedVoices] = useState<Array<{ name: string; description?: string }>>([]);
  const [selectedVoice, setSelectedVoice] = useState<string>("");
  const [micLevel, setMicLevel] = useState(0);
  const [timeline, setTimeline] = useState<TimelineItem[]>([]);
  const [liveTranscript, setLiveTranscript] = useState("");
  const [audioChatBusy, setAudioChatBusy] = useState(false);
  const [audioChatPrompt, setAudioChatPrompt] = useState("");
  const [audioChatResult, setAudioChatResult] = useState<AudioChatResult | null>(null);
  const [audioChatError, setAudioChatError] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const procRef = useRef<ScriptProcessorNode | null>(null);
  const nextPlayTimeRef = useRef<number>(0);

  const llada3Model = models.find((m) => m.descriptor.family === "llada3-live");
  const atdModel = models.find((m) => m.descriptor.family === "fish-atd");
  const thinkerModel = models.find((m) => m.descriptor.family === "fish-thinker");
  const ttsModel =
    models.find(
      (m) =>
        (m.descriptor.family === "cosyvoice3" || m.descriptor.family === "voxcpm") &&
        m.state === "ready",
    ) ??
    models.find((m) => m.descriptor.family === "cosyvoice3" || m.descriptor.family === "voxcpm");
  const isCosyVoice3Talker = ttsModel?.descriptor.family === "cosyvoice3";
  const hasFishTrio = Boolean(atdModel || thinkerModel);
  const [engine, setEngine] = useState<RealtimeEngine>(() =>
    llada3Model ? "llada3-live" : "fish-trio",
  );
  const userPickedEngineRef = useRef(false);

  useEffect(() => {
    if (!userPickedEngineRef.current && llada3Model && !hasFishTrio) {
      setEngine("llada3-live");
    }
  }, [hasFishTrio, llada3Model]);

  useEffect(() => {
    let active = true;
    void fetch("/v1/audio/voices")
      .then((resp) => (resp.ok ? resp.json() : null))
      .then((data: { voices?: Array<{ name: string; description?: string }> } | null) => {
        if (!active || !data?.voices) return;
        setSavedVoices(data.voices);
        setSelectedVoice((prev) => prev || data.voices?.[0]?.name || "");
      })
      .catch(() => {
        // Ignore voice-list fetch errors when audio server is not mounted
      });
    return () => {
      active = false;
    };
  }, []);

  const appendEvent = useCallback(
    (kind: TimelineItem["kind"], label: string, detail: string) => {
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

  const stopCall = useCallback(() => {
    if (procRef.current) {
      procRef.current.disconnect();
      procRef.current = null;
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close();
      audioCtxRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    nextPlayTimeRef.current = 0;
    setMicLevel(0);
    setCallState("disconnected");
  }, []);

  useEffect(() => {
    return () => {
      stopCall();
    };
  }, [stopCall]);

  const schedulePlayback = useCallback((b64: string) => {
    const ctx = audioCtxRef.current;
    if (!ctx) return;
    const samples = base64ToPcm16Float(b64);
    if (samples.length === 0) return;
    const buf = ctx.createBuffer(1, samples.length, 24000);
    buf.getChannelData(0).set(samples);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const startAt = Math.max(ctx.currentTime + 0.02, nextPlayTimeRef.current);
    src.start(startAt);
    nextPlayTimeRef.current = startAt + buf.duration;
  }, []);

  const startCall = useCallback(async () => {
    if (callState !== "disconnected") return;
    setCallState("connecting");
    setLiveTranscript("");
    const talkerLabel = isCosyVoice3Talker ? "CosyVoice3" : "VoxCPM2";
    appendEvent("system", "Connecting", `Opening WS /v1/realtime (ATD + Thinker + ${talkerLabel})...`);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: 24000,
          echoCancellation: true,
          noiseSuppression: true,
        },
      });
      streamRef.current = stream;

      const ctx = new AudioContext({ sampleRate: 24000 });
      audioCtxRef.current = ctx;
      nextPlayTimeRef.current = ctx.currentTime;

      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${proto}//${window.location.host}/v1/realtime`);
      wsRef.current = ws;

      ws.onopen = () => {
        const sessionPayload: Record<string, unknown> = {
          instructions,
          input_audio_format: "pcm16",
          output_audio_format: "pcm16",
        };
        const voiceChoice = selectedVoice.trim();
        if (voiceChoice) {
          sessionPayload.voice = voiceChoice;
        }
        ws.send(
          JSON.stringify({
            type: "session.update",
            session: sessionPayload,
          }),
        );
        onModelActivity();
      };

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(String(evt.data));
          switch (msg.type) {
            case "session.created":
              setCallState("idle");
              appendEvent("system", "Session Ready", `${msg.model} (${msg.session_id})`);
              break;
            case "input_audio_buffer.speech_started":
              setCallState("user_speaking");
              nextPlayTimeRef.current = audioCtxRef.current?.currentTime ?? 0;
              appendEvent("user", "Speech Started", `t=${msg.audio_start_ms} ms (ATD EV_TAKEN)`);
              break;
            case "input_audio_buffer.speech_stopped":
              appendEvent("user", "Turn End", `t=${msg.audio_end_ms} ms (ATD EV_TURN_END)`);
              break;
            case "response.created":
              setCallState("assistant_speaking");
              setLiveTranscript("");
              appendEvent("assistant", "Speaking", msg.response_id);
              break;
            case "response.audio.delta":
              schedulePlayback(msg.delta);
              break;
            case "response.audio_transcript.delta":
              setLiveTranscript((prev) => (prev ? `${prev} ${msg.delta}` : msg.delta));
              break;
            case "response.function_call_arguments.done":
              appendEvent("tool", `Tool: ${msg.name}`, msg.arguments);
              break;
            case "response.done":
              setCallState("idle");
              appendEvent(
                "assistant",
                msg.status === "cancelled" ? "Interrupted (Barge-in)" : "Response Done",
                msg.heard_transcript || "(empty)",
              );
              break;
            case "error":
              appendEvent("error", msg.error?.code ?? "error", msg.error?.message ?? "unknown");
              break;
            default:
              break;
          }
        } catch {
          // ignore malformed frame
        }
      };

      ws.onerror = () => {
        appendEvent("error", "WebSocket Error", "Connection to /v1/realtime failed");
        stopCall();
      };

      ws.onclose = () => {
        appendEvent("system", "Disconnected", "Realtime voice session closed");
        stopCall();
      };

      const source = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(2048, 1, 1);
      procRef.current = proc;
      proc.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        let sumSq = 0;
        for (let i = 0; i < input.length; i += 1) {
          sumSq += input[i] * input[i];
        }
        const rms = Math.sqrt(sumSq / input.length);
        setMicLevel(Math.min(1, rms * 6));
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(
            JSON.stringify({
              type: "input_audio_buffer.append",
              audio: pcm16ToBase64(input),
            }),
          );
        }
      };
      source.connect(proc);
      proc.connect(ctx.destination);
    } catch (err) {
      appendEvent("error", "Mic / Connection Failed", String(err));
      stopCall();
    }
  }, [
    appendEvent,
    callState,
    instructions,
    isCosyVoice3Talker,
    onModelActivity,
    schedulePlayback,
    selectedVoice,
    stopCall,
  ]);

  const sendCancel = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "response.cancel" }));
      nextPlayTimeRef.current = audioCtxRef.current?.currentTime ?? 0;
    }
  }, []);

  const handleWavUpload = useCallback(
    async (file: File) => {
      setAudioChatBusy(true);
      setAudioChatError(null);
      setAudioChatResult(null);
      try {
        const arr = new Uint8Array(await file.arrayBuffer());
        let bin = "";
        for (let i = 0; i < arr.length; i += 1) {
          bin += String.fromCharCode(arr[i]);
        }
        const b64 = btoa(bin);
        const content: Array<Record<string, unknown>> = [
          { type: "input_audio", input_audio: { data: b64, format: "wav" } },
        ];
        if (audioChatPrompt.trim()) {
          content.push({ type: "text", text: audioChatPrompt.trim() });
        }
        const resp = await fetch("/v1/realtime/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            messages: [
              { role: "system", content: instructions },
              { role: "user", content },
            ],
            enable_thinking: true,
            max_tokens: 512,
          }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.error ?? `HTTP ${resp.status}`);
        }
        setAudioChatResult(data as AudioChatResult);
        onModelActivity();
      } catch (err) {
        setAudioChatError(String(err));
      } finally {
        setAudioChatBusy(false);
      }
    },
    [audioChatPrompt, instructions, onModelActivity],
  );

  const badgeTone =
    callState === "user_speaking"
      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30"
      : callState === "assistant_speaking"
        ? "bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30"
        : callState === "idle"
          ? "bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/30"
          : "bg-black/5 text-black/60 dark:bg-white/10 dark:text-white/60 border-black/10 dark:border-white/10";

  return (
    <div className="flex h-full w-full flex-col overflow-y-auto px-6 py-6">
      <div className="mx-auto flex w-full max-w-5xl flex-col gap-6">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-black/10 pb-4 dark:border-white/10">
          <div>
            <div className="flex items-center gap-2.5">
              <Radio className="h-5 w-5 text-[#d97757]" />
              <h1 className="text-xl font-semibold tracking-tight">Realtime Voice (Full-Duplex)</h1>
            </div>
            <p className="mt-1 text-sm opacity-65">
              {engine === "llada3-live"
                ? "LLaDA3.0-Live · Unified Single-Model Full-Duplex S2S (AuT Left-8 + 7.9B-A1.3B KDA/MLA Thinker + 2.4B Talker/MTP + 24 kHz Code2Wav)"
                : `Fish Realtime1-Mini ATD (320 ms) + Thinker (35B-A3B Speech-In) + ${
                    isCosyVoice3Talker ? "CosyVoice3 (24 kHz)" : "VoxCPM2"
                  } Streaming TTS`}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="inline-flex rounded-xl border border-black/10 bg-black/[0.03] p-0.5 dark:border-white/10 dark:bg-white/[0.04]">
              <button
                type="button"
                onClick={() => {
                  userPickedEngineRef.current = true;
                  setEngine("llada3-live");
                }}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
                  engine === "llada3-live"
                    ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                    : "opacity-65 hover:opacity-100"
                }`}
              >
                <Cpu className="h-3.5 w-3.5" />
                <span>LLaDA3.0-Live</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  userPickedEngineRef.current = true;
                  setEngine("fish-trio");
                }}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
                  engine === "fish-trio"
                    ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                    : "opacity-65 hover:opacity-100"
                }`}
              >
                <Radio className="h-3.5 w-3.5" />
                <span>Fish Trio</span>
              </button>
            </div>
            {engine === "fish-trio" && (
              <div className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${badgeTone}`}>
                <Activity className="h-3.5 w-3.5" />
                <span>{callState.replace("_", " ").toUpperCase()}</span>
              </div>
            )}
          </div>
        </div>

        {engine === "llada3-live" ? (
          <Llada3LiveWorkbench model={llada3Model} onModelActivity={onModelActivity} />
        ) : (
          <>

        {/* Resident trio status cards */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          {[
            { label: "Turn Detection (ATD)", snap: atdModel, fallback: "fish-atd" },
            { label: "Speech Brain (Thinker)", snap: thinkerModel, fallback: "fish-thinker" },
            {
              label:
                ttsModel?.descriptor.family === "cosyvoice3"
                  ? "Streaming Voice (CosyVoice3 · 24 kHz)"
                  : "Streaming Voice (Talker)",
              snap: ttsModel,
              fallback: "cosyvoice3 / voxcpm2",
            },
          ].map(({ label, snap, fallback }) => (
            <div
              key={label}
              className="rounded-xl border border-black/10 bg-black/[0.02] p-3.5 dark:border-white/10 dark:bg-white/[0.03]"
            >
              <div className="text-xs font-medium opacity-60">{label}</div>
              <div className="mt-1 flex items-center justify-between gap-2">
                <span className="truncate text-sm font-semibold">
                  {snap?.descriptor.id ?? fallback}
                </span>
                <span
                  className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                    snap?.state === "ready"
                      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                      : snap
                        ? "bg-black/8 text-black/70 dark:bg-white/10 dark:text-white/70"
                        : "bg-red-500/15 text-red-700 dark:text-red-300"
                  }`}
                >
                  {snap?.state ?? "not configured"}
                </span>
              </div>
            </div>
          ))}
        </div>

        {/* Live Full-Duplex Controls */}
        <div className="rounded-2xl border border-black/10 bg-black/[0.02] p-5 dark:border-white/10 dark:bg-white/[0.03]">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              {callState === "disconnected" ? (
                <button
                  type="button"
                  onClick={() => void startCall()}
                  className="inline-flex items-center gap-2 rounded-xl bg-[#d97757] px-4 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-[#c56747]"
                >
                  <Phone className="h-4 w-4" />
                  <span>Start Full-Duplex Call</span>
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
                    onClick={sendCancel}
                    className="inline-flex items-center gap-2 rounded-xl border border-black/15 px-3.5 py-2.5 text-sm font-medium transition hover:bg-black/5 dark:border-white/15 dark:hover:bg-white/10"
                  >
                    <Square className="h-3.5 w-3.5" />
                    <span>Interrupt</span>
                  </button>
                </>
              )}
            </div>

            {/* Live mic level meter */}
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

          <div className="mt-4">
            <label className="block text-xs font-medium opacity-65">
              Saved Voice {isCosyVoice3Talker ? "(required for CosyVoice3)" : "(optional)"}
            </label>
            <div className="mt-1.5 flex flex-wrap items-center gap-2">
              <select
                value={selectedVoice}
                onChange={(e) => setSelectedVoice(e.target.value)}
                disabled={callState !== "disconnected"}
                className="min-w-[200px] rounded-xl border border-black/15 bg-white px-3 py-2 text-sm focus:border-[#d97757] focus:outline-none disabled:opacity-60 dark:border-white/15 dark:bg-black/30"
              >
                <option value="">Default (server fallback)</option>
                {savedVoices.map((v) => (
                  <option key={v.name} value={v.name}>
                    {v.name}
                    {v.description ? ` — ${v.description}` : ""}
                  </option>
                ))}
              </select>
              {isCosyVoice3Talker && savedVoices.length === 0 && (
                <span className="text-xs text-amber-700 dark:text-amber-300">
                  No saved voice found yet. Save a reference clip on the Speech page first.
                </span>
              )}
            </div>
          </div>

          <div className="mt-4">
            <label className="block text-xs font-medium opacity-65">System Instructions</label>
            <textarea
              value={instructions}
              onChange={(e) => setInstructions(e.target.value)}
              rows={2}
              className="mt-1.5 w-full rounded-xl border border-black/10 bg-white/80 px-3 py-2 text-sm outline-none focus:border-[#d97757] dark:border-white/10 dark:bg-black/30"
            />
          </div>

          {liveTranscript && (
            <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-amber-500/25 bg-amber-500/10 p-3 text-sm">
              <Volume2 className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
              <div>{liveTranscript}</div>
            </div>
          )}
        </div>

        {/* One-shot Speech-In Reasoning Test (POST /v1/realtime/chat) */}
        <div className="rounded-2xl border border-black/10 bg-black/[0.02] p-5 dark:border-white/10 dark:bg-white/[0.03]">
          <div className="flex items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold">Direct Speech-In Reasoning Test (WAV → Thinker)</h2>
              <p className="mt-0.5 text-xs opacity-60">
                Upload a WAV clip to test direct audio understanding, &lt;think&gt; trace, and tool calls without ASR.
              </p>
            </div>
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-black/15 px-3.5 py-2 text-xs font-medium transition hover:bg-black/5 dark:border-white/15 dark:hover:bg-white/10">
              <Upload className="h-3.5 w-3.5" />
              <span>{audioChatBusy ? "Running Thinker..." : "Upload WAV"}</span>
              <input
                type="file"
                accept=".wav,audio/wav"
                disabled={audioChatBusy}
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void handleWavUpload(file);
                  e.target.value = "";
                }}
              />
            </label>
          </div>
          <input
            type="text"
            value={audioChatPrompt}
            onChange={(e) => setAudioChatPrompt(e.target.value)}
            placeholder="Optional trailing instruction (e.g. Answer in one sentence)"
            className="mt-3 w-full rounded-xl border border-black/10 bg-white/80 px-3 py-2 text-xs outline-none focus:border-[#d97757] dark:border-white/10 dark:bg-black/30"
          />

          {audioChatError && (
            <div className="mt-3 rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-700 dark:text-red-300">
              {audioChatError}
            </div>
          )}

          {audioChatResult && (
            <div className="mt-3 space-y-2.5 text-sm">
              {audioChatResult.reasoning_content && (
                <div className="rounded-xl border border-black/10 bg-black/[0.03] p-3 text-xs opacity-80 dark:border-white/10 dark:bg-white/[0.04]">
                  <div className="mb-1 flex items-center gap-1.5 font-medium opacity-70">
                    <Brain className="h-3.5 w-3.5" />
                    <span>Thinking</span>
                  </div>
                  <div className="whitespace-pre-wrap">{audioChatResult.reasoning_content}</div>
                </div>
              )}
              <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/10 p-3">
                <div className="whitespace-pre-wrap">{audioChatResult.content}</div>
                <div className="mt-1.5 text-[11px] opacity-60">
                  {audioChatResult.model} · {audioChatResult.generated_tokens} tokens
                </div>
              </div>
              {audioChatResult.tool_calls.length > 0 && (
                <div className="rounded-xl border border-sky-500/25 bg-sky-500/10 p-3 text-xs">
                  <div className="mb-1 flex items-center gap-1.5 font-medium">
                    <Wrench className="h-3.5 w-3.5" />
                    <span>Tool Calls</span>
                  </div>
                  <pre className="overflow-x-auto">{JSON.stringify(audioChatResult.tool_calls, null, 2)}</pre>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Event Timeline */}
        <div className="rounded-2xl border border-black/10 bg-black/[0.02] p-5 dark:border-white/10 dark:bg-white/[0.03]">
          <h2 className="text-sm font-semibold">Duplex Event Timeline</h2>
          {timeline.length === 0 ? (
            <p className="mt-2 text-xs opacity-55">
              Start a call to see live ATD turn events, eager drafts, barge-ins, and heard transcripts.
            </p>
          ) : (
            <div className="mt-3 space-y-2">
              {timeline.map((item) => (
                <div
                  key={item.id}
                  className="flex items-baseline justify-between gap-3 rounded-lg border border-black/5 bg-white/60 px-3 py-2 text-xs dark:border-white/5 dark:bg-black/20"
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
          </>
        )}
      </div>
    </div>
  );
}
