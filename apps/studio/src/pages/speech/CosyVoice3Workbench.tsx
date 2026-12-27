import {
  Check,
  ChevronDown,
  Copy,
  Dices,
  Download,
  Loader2,
  Play,
  Radio,
  RefreshCw,
  Sparkles,
  Square,
  Star,
  Trash2,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { copyTextToClipboard } from "../../clipboard";
import { WaveformPlayer } from "../../components/studio/WaveformPlayer";
import {
  createStreamingPcmPlayer,
  decodeAudioFileToWav,
  type StreamingPcmPlayer,
} from "../../lib/audioUtils";
import {
  deleteArtifact,
  fetchHistory,
  formatBytes,
  formatTimeAgo,
  type HistoryEntry,
} from "../../runtimeApi";
import type { SavedVoxVoice } from "./VoxCpmWorkbench";

interface CosyVoice3WorkbenchProps {
  modelId?: string;
  savedVoices: SavedVoxVoice[];
  onRefreshVoices: () => void;
  onModelActivity: () => void;
}

const STYLE_PRESETS = [
  { id: "", label: "Natural", instruct: "" },
  { id: "podcast", label: "Warm Podcast", instruct: "请用自然温暖的播客主持人语气播报。" },
  { id: "sichuan", label: "四川话", instruct: "请用四川话说这句话。" },
  { id: "cantonese", label: "粤语", instruct: "请用广东话说这句话。" },
  { id: "cheerful", label: "Cheerful", instruct: "请用开心轻快、充满活力的语气说。" },
  { id: "whisper", label: "Whisper", instruct: "请用轻声细语、温柔舒缓的语气说。" },
  { id: "__custom__", label: "Custom…", instruct: "" },
];

const SAMPLE_TEXTS = [
  {
    label: "日常中英",
    text: "你好，欢迎使用 Tensa 原生语音引擎，当前距离 5.5 米，测试正常！",
  },
  {
    label: "多音字纠偏",
    text: "他[x][íng]走在银[h][áng]门口，对这篇报道[j][ǐ]予了高度评价。",
  },
  {
    label: "English",
    text: "Welcome to Tensa Speech Studio. Every voice runs locally on your computer with natural pacing and instant playback.",
  },
];

export function CosyVoice3Workbench({
  modelId,
  savedVoices,
  onRefreshVoices,
  onModelActivity,
}: CosyVoice3WorkbenchProps) {
  const [text, setText] = useState(SAMPLE_TEXTS[0].text);
  const [selectedVoice, setSelectedVoice] = useState("");
  const [refAudioBase64, setRefAudioBase64] = useState<string | null>(null);
  const [refAudioName, setRefAudioName] = useState<string | null>(null);
  const [refAudioSecs, setRefAudioSecs] = useState<number | null>(null);
  const [promptText, setPromptText] = useState("");

  // Everyday speech controls
  const [speed, setSpeed] = useState(1.0);
  const [preservePitch, setPreservePitch] = useState(true);
  const [pitchSemitones, setPitchSemitones] = useState(0);
  const [stylePreset, setStylePreset] = useState("");
  const [customInstruct, setCustomInstruct] = useState("");

  // Optional advanced controls (collapsed by default)
  const [topK, setTopK] = useState(25);
  const [seedInput, setSeedInput] = useState("");

  const [busy, setBusy] = useState(false);
  const [streamingMode, setStreamingMode] = useState(false);
  const [statusNote, setStatusNote] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [durationLabel, setDurationLabel] = useState<string | null>(null);
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const streamPlayerRef = useRef<StreamingPcmPlayer | null>(null);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);

  const activeModelId = modelId ?? "cosyvoice3-8bit";

  // Auto-select the first saved voice when available and nothing is selected yet.
  useEffect(() => {
    if (!selectedVoice && !refAudioBase64 && savedVoices.length > 0) {
      setSelectedVoice(savedVoices[0].name);
    }
  }, [savedVoices, selectedVoice, refAudioBase64]);

  const activeInstruct = useMemo(() => {
    if (stylePreset === "__custom__") return customInstruct.trim();
    const found = STYLE_PRESETS.find((p) => p.id === stylePreset);
    return found?.instruct ?? "";
  }, [stylePreset, customInstruct]);

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const items = await fetchHistory("tts", 40);
      setHistory(
        items
          .filter((item) => {
            const eng = item.metadata?.engine;
            return eng === "cosyvoice3" || item.modelId.toLowerCase().includes("cosyvoice");
          })
          .slice(0, 15),
      );
    } catch {
      // Ignore transient history errors.
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      streamPlayerRef.current?.dispose();
    };
  }, []);

  useEffect(() => {
    return () => {
      if (audioUrl?.startsWith("blob:")) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  const previewSavedVoice = (voiceName: string) => {
    if (!previewAudioRef.current) return;
    previewAudioRef.current.src = `/v1/audio/voices/${encodeURIComponent(voiceName)}/audio`;
    void previewAudioRef.current.play().catch(() => {});
  };

  const handleUploadRef = async (file: File | null) => {
    if (!file) return;
    setError(null);
    try {
      const decoded = await decodeAudioFileToWav(file);
      setRefAudioBase64(decoded.base64);
      setRefAudioName(file.name);
      setRefAudioSecs(decoded.durationSecs);
      setSelectedVoice("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not read that audio file.");
    }
  };

  const stopGeneration = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    streamPlayerRef.current?.stopPlayback();
    setBusy(false);
    setStreamingMode(false);
    setStatusNote("");
  }, []);

  const handleSynthesize = useCallback(
    async (stream: boolean) => {
      const trimmed = text.trim();
      if (!trimmed || busy) return;
      if (!selectedVoice && !refAudioBase64) {
        setError("Choose a voice on the left or upload a short 3–15 s audio clip first.");
        return;
      }

      stopGeneration();
      setBusy(true);
      setStreamingMode(stream);
      setError(null);
      setDurationLabel(null);
      setStatusNote(stream ? "Speaking…" : "Generating audio…");

      const ctrl = new AbortController();
      abortRef.current = ctrl;

      const parsedSeed = seedInput.trim() ? Number(seedInput.trim()) : undefined;
      const body: Record<string, unknown> = {
        model: activeModelId,
        input: trimmed,
        response_format: stream ? "pcm" : "wav",
        stream,
        speed,
        preserve_pitch: preservePitch,
        pitch_semitones: pitchSemitones,
        top_k: topK,
      };
      if (parsedSeed !== undefined && Number.isFinite(parsedSeed)) {
        body.seed = Math.max(0, Math.floor(parsedSeed));
      }
      if (selectedVoice) body.voice = selectedVoice;
      if (refAudioBase64) body.ref_audio_base64 = refAudioBase64;
      if (promptText.trim() && !activeInstruct) body.prompt_text = promptText.trim();
      if (activeInstruct) body.instruct = activeInstruct;

      try {
        const resp = await fetch("/v1/audio/speech", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
          signal: ctrl.signal,
        });
        if (!resp.ok) {
          const errText = await resp.text();
          throw new Error(errText || `HTTP ${resp.status}`);
        }

        if (stream && resp.body) {
          const srHeader = Number(resp.headers.get("x-audio-sample-rate") || "24000");
          const sr = Number.isFinite(srHeader) && srHeader > 0 ? srHeader : 24000;
          streamPlayerRef.current?.dispose();
          const player = createStreamingPcmPlayer(sr, true);
          streamPlayerRef.current = player;

          const reader = resp.body.getReader();
          let totalBytes = 0;
          let started = false;
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            if (value && value.byteLength > 0) {
              if (!started) {
                started = true;
                setStatusNote("Playing live…");
              }
              totalBytes += value.byteLength;
              player.pushPcm16(value, sr);
            }
          }
          const durSecs = totalBytes / (2 * sr);
          const wavBlob = player.finishToWav();
          setAudioUrl(URL.createObjectURL(wavBlob));
          setDurationLabel(`${durSecs.toFixed(1)}s`);
          setStatusNote("");
        } else {
          const blob = await resp.blob();
          const durH = resp.headers.get("x-cosyvoice3-duration-secs");
          setAudioUrl(URL.createObjectURL(blob));
          setDurationLabel(durH ? `${Number(durH).toFixed(1)}s` : null);
          setStatusNote("");
          void loadHistory();
        }
        onModelActivity();
      } catch (err) {
        if ((err as { name?: string })?.name !== "AbortError") {
          setError(err instanceof Error ? err.message : "Could not generate speech.");
        }
        setStatusNote("");
      } finally {
        abortRef.current = null;
        setBusy(false);
        setStreamingMode(false);
      }
    },
    [
      text,
      busy,
      selectedVoice,
      refAudioBase64,
      stopGeneration,
      seedInput,
      activeModelId,
      speed,
      preservePitch,
      pitchSemitones,
      topK,
      promptText,
      activeInstruct,
      loadHistory,
      onModelActivity,
    ],
  );

  const cliPreview = useMemo(() => {
    const payload: Record<string, unknown> = {
      model: activeModelId,
      input: text.trim().slice(0, 80) || "你好，欢迎使用 Tensa",
      stream: true,
      response_format: "pcm",
    };
    if (selectedVoice) payload.voice = selectedVoice;
    if (speed !== 1.0) payload.speed = speed;
    if (!preservePitch) payload.preserve_pitch = false;
    if (pitchSemitones !== 0) payload.pitch_semitones = pitchSemitones;
    if (activeInstruct) payload.instruct = activeInstruct;
    return `curl -X POST http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" -d '${JSON.stringify(payload)}' -o out.pcm`;
  }, [activeModelId, text, selectedVoice, speed, preservePitch, pitchSemitones, activeInstruct]);

  const handleCopyCmd = async () => {
    await copyTextToClipboard(cliPreview);
    setCopiedCmd(true);
    setTimeout(() => setCopiedCmd(false), 1500);
  };

  const handleDeleteClip = async (id: string) => {
    try {
      await deleteArtifact(id);
      setHistory((prev) => prev.filter((item) => item.id !== id));
    } catch {
      // Ignore delete error.
    }
  };

  return (
    <div className="grid min-h-0 w-full flex-1 grid-cols-1 overflow-hidden bg-[#FAF9F5] lg:grid-cols-[minmax(380px,460px)_minmax(0,1fr)] dark:bg-[#141413]">
      <audio ref={previewAudioRef} className="hidden" />

      {/* Left Column: Voice, Speed / Pitch / Style, and collapsed Advanced */}
      <aside className="space-y-4 overflow-y-auto border-b border-[#E5E2D9] bg-[#F5F3EC]/60 p-4 lg:border-r lg:border-b-0 dark:border-[#2A2A27] dark:bg-[#181816]">
        {/* Step 1: Choose Voice */}
        <div className="space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
              1. Choose Voice
            </span>
            <button
              type="button"
              onClick={onRefreshVoices}
              className="inline-flex items-center gap-1 text-[11px] text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
            >
              <RefreshCw className="h-3 w-3" />
              Refresh
            </button>
          </div>

          {savedVoices.length > 0 && (
            <div className="grid grid-cols-2 gap-1.5">
              {savedVoices.map((v) => {
                const active = selectedVoice === v.name && !refAudioBase64;
                return (
                  <div
                    key={v.name}
                    className={`flex items-center justify-between gap-1 rounded-xl border px-2.5 py-2 text-xs transition ${
                      active
                        ? "border-[#D97757] bg-[#D97757]/12 dark:bg-[#D97757]/20"
                        : "border-[#E5E2D9] bg-white hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedVoice(v.name);
                        setRefAudioBase64(null);
                        setRefAudioName(null);
                        setRefAudioSecs(null);
                      }}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="flex items-center gap-1 truncate font-semibold text-[#141413] dark:text-[#F4F3EE]">
                        <Star className="h-3 w-3 shrink-0 text-[#D97757]" />
                        <span className="truncate">{v.description || v.name}</span>
                      </div>
                      {v.durationSecs ? (
                        <div className="mt-0.5 text-[10px] text-[#8C8A82]">
                          {v.durationSecs.toFixed(1)}s voice clip
                        </div>
                      ) : null}
                    </button>
                    <button
                      type="button"
                      title="Preview voice"
                      onClick={() => previewSavedVoice(v.name)}
                      className="shrink-0 rounded p-1 text-[#6B6A64] hover:bg-black/10 dark:hover:bg-white/10"
                    >
                      <Play className="h-3 w-3" />
                    </button>
                  </div>
                );
              })}
            </div>
          )}

          {/* Optional one-off clip upload (open by default only when user has no saved voices) */}
          <details
            open={savedVoices.length === 0 || Boolean(refAudioName)}
            className="rounded-xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
          >
            <summary className="flex cursor-pointer list-none items-center justify-between text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
              <span>
                {refAudioName
                  ? `Using uploaded clip: ${refAudioName}`
                  : "Or use a temporary audio clip (3–15s)"}
              </span>
              <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[#8C8A82]" />
            </summary>
            <div className="mt-2.5 space-y-2 border-t border-[#ECE9DF] pt-2.5 dark:border-[#2A2A27]">
              <div className="flex items-center justify-between gap-2">
                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs font-medium text-[#141413] hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]">
                  <Upload className="h-3.5 w-3.5" />
                  {refAudioName ? "Replace Audio" : "Upload Audio"}
                  <input
                    type="file"
                    accept="audio/*"
                    className="hidden"
                    onChange={(e) => void handleUploadRef(e.target.files?.[0] ?? null)}
                  />
                </label>
                {refAudioName && (
                  <button
                    type="button"
                    onClick={() => {
                      setRefAudioBase64(null);
                      setRefAudioName(null);
                      setRefAudioSecs(null);
                      if (savedVoices.length > 0) setSelectedVoice(savedVoices[0].name);
                    }}
                    className="text-xs text-[#6B6A64] hover:text-red-600 dark:text-[#9E9C94]"
                  >
                    Clear
                  </button>
                )}
              </div>
              {refAudioName && refAudioSecs !== null && (
                <div className="rounded-lg bg-emerald-500/10 px-2.5 py-1 text-[11px] text-emerald-700 dark:text-emerald-300">
                  {refAudioName} · {refAudioSecs.toFixed(1)}s
                </div>
              )}
              <textarea
                value={promptText}
                onChange={(e) => setPromptText(e.target.value)}
                rows={2}
                placeholder="Optional: what is spoken in the clip (helps match your voice more closely)"
                className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
              />
            </div>
          </details>
        </div>

        {/* Step 2: Speed, Pitch & Style */}
        <div className="space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-3.5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <div className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
            2. Speed, Pitch &amp; Style
          </div>

          {/* Speed */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[#57564F] dark:text-[#B5B3AB]">Speed</span>
              <span className="font-mono font-semibold">{speed.toFixed(2)}×</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={2.0}
              step={0.05}
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
              className="w-full accent-[#D97757]"
            />
            <div className="flex items-center justify-between gap-2">
              <div className="flex gap-1">
                {[0.8, 1.0, 1.2, 1.5].map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => setSpeed(s)}
                    className={`rounded-full px-2 py-0.5 font-mono text-[10px] ${
                      Math.abs(speed - s) < 0.01
                        ? "bg-[#D97757] text-white"
                        : "border border-[#E5E2D9] text-[#6B6A64] dark:border-[#2E2E2B] dark:text-[#9E9C94]"
                    }`}
                  >
                    {s}x
                  </button>
                ))}
              </div>
              <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-[#57564F] dark:text-[#B5B3AB]">
                <input
                  type="checkbox"
                  checked={preservePitch}
                  onChange={(e) => setPreservePitch(e.target.checked)}
                  className="accent-[#D97757]"
                />
                Preserve pitch
              </label>
            </div>
          </div>

          {/* Pitch */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[#57564F] dark:text-[#B5B3AB]">Pitch Shift</span>
              <span className="font-mono font-semibold">
                {pitchSemitones >= 0 ? `+${pitchSemitones.toFixed(1)}` : pitchSemitones.toFixed(1)}{" "}
                st
              </span>
            </div>
            <input
              type="range"
              min={-4}
              max={4}
              step={0.5}
              value={pitchSemitones}
              onChange={(e) => setPitchSemitones(Number(e.target.value))}
              className="w-full accent-[#D97757]"
            />
            <div className="flex flex-wrap gap-1">
              {[
                { val: -2, label: "Deep -2" },
                { val: -1, label: "Warm -1" },
                { val: 0, label: "Original 0" },
                { val: 1, label: "Bright +1" },
                { val: 2, label: "Higher +2" },
              ].map((p) => (
                <button
                  key={p.val}
                  type="button"
                  onClick={() => setPitchSemitones(p.val)}
                  className={`rounded-full px-2 py-0.5 text-[10px] ${
                    Math.abs(pitchSemitones - p.val) < 0.01
                      ? "bg-[#D97757] text-white"
                      : "border border-[#E5E2D9] text-[#6B6A64] dark:border-[#2E2E2B] dark:text-[#9E9C94]"
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          {/* Speaking Style / Dialect */}
          <div className="space-y-1.5">
            <div className="text-xs text-[#57564F] dark:text-[#B5B3AB]">
              Speaking Style / Dialect
            </div>
            <div className="flex flex-wrap gap-1">
              {STYLE_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => setStylePreset(p.id)}
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium transition ${
                    stylePreset === p.id
                      ? "bg-[#D97757] text-white"
                      : "border border-[#E5E2D9] bg-[#FAF9F5] text-[#57564F] hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#B5B3AB]"
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
            {stylePreset === "__custom__" && (
              <input
                type="text"
                value={customInstruct}
                onChange={(e) => setCustomInstruct(e.target.value)}
                placeholder="e.g. Speak gently like a bedtime story / 用轻松聊天的语气说"
                className="mt-1.5 w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
              />
            )}
          </div>
        </div>

        {/* Collapsible Advanced Settings (closed by default for everyday users) */}
        <details className="rounded-2xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <summary className="flex cursor-pointer list-none items-center justify-between text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
            <span>Advanced Settings</span>
            <span className="inline-flex items-center gap-1 text-[11px] text-[#8C8A82]">
              Optional
              <ChevronDown className="h-3.5 w-3.5" />
            </span>
          </summary>
          <div className="mt-3 space-y-3 border-t border-[#ECE9DF] pt-3 text-xs dark:border-[#2A2A27]">
            <div className="space-y-1">
              <div className="flex justify-between text-[11px]">
                <span className="text-[#6B6A64] dark:text-[#9E9C94]">Expressiveness</span>
                <span className="font-mono font-medium text-[#141413] dark:text-[#F4F3EE]">
                  {topK}
                </span>
              </div>
              <input
                type="range"
                min={5}
                max={60}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full accent-[#D97757]"
              />
              <p className="text-[10px] text-[#8C8A82]">
                Lower is steadier; higher adds more vocal variation.
              </p>
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Seed</span>
              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  placeholder="Default"
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                  className="w-24 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-1 font-mono text-xs text-[#141413] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
                />
                <button
                  type="button"
                  onClick={() => setSeedInput(String(Math.floor(Math.random() * 100_000)))}
                  title="Randomize seed"
                  className="rounded-lg border border-[#E5E2D9] p-1.5 text-[#6B6A64] hover:text-[#141413] dark:border-[#2E2E2B] dark:text-[#9E9C94]"
                >
                  <Dices className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className="pt-1">
              <button
                type="button"
                onClick={() => void handleCopyCmd()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E2D9] px-2.5 py-1.5 text-[11px] text-[#6B6A64] hover:text-[#141413] dark:border-[#2E2E2B] dark:text-[#9E9C94]"
              >
                {copiedCmd ? (
                  <Check className="h-3.5 w-3.5 text-emerald-600" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copiedCmd ? "Copied API command" : "Copy API command (curl)"}
              </button>
            </div>
          </div>
        </details>
      </aside>

      {/* Right Column: Text Input, Output Waveform & Recent Clips */}
      <section className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto p-5">
        <div className="w-full space-y-4">
          {/* Step 3: Text & Actions */}
          <div className="space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                3. Enter Text &amp; Speak
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                {SAMPLE_TEXTS.map((s) => (
                  <button
                    key={s.label}
                    type="button"
                    onClick={() => setText(s.text)}
                    className="rounded-full border border-[#E5E2D9] px-2.5 py-0.5 text-[10px] text-[#57564F] hover:border-[#D97757] dark:border-[#2E2E2B] dark:text-[#B5B3AB]"
                  >
                    {s.label}
                  </button>
                ))}
                <span className="font-mono text-[10px] text-[#8C8A82]">
                  {text.length} chars · ⌘+Enter
                </span>
              </div>
            </div>

            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  e.preventDefault();
                  void handleSynthesize(true);
                }
              }}
              rows={6}
              placeholder="Type or paste anything you'd like to hear spoken aloud… Tip: replace a tricky Chinese character with its pinyin like [x][íng] or [h][áng], or add [breath] / [laughter]."
              className="w-full resize-y rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3 text-sm leading-relaxed text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
            />

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={busy || !text.trim()}
                onClick={() => void handleSynthesize(true)}
                className="inline-flex items-center gap-2 rounded-xl bg-[#D97757] px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-[#C66545] disabled:opacity-45"
              >
                {busy && streamingMode ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Radio className="h-4 w-4" />
                )}
                Speak Now
              </button>

              <button
                type="button"
                disabled={busy || !text.trim()}
                onClick={() => void handleSynthesize(false)}
                className="inline-flex items-center gap-2 rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] px-4 py-2 text-xs font-medium text-[#141413] transition hover:border-[#D97757]/60 disabled:opacity-45 dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
              >
                {busy && !streamingMode ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Sparkles className="h-4 w-4" />
                )}
                Generate &amp; Save WAV
              </button>

              {busy && (
                <button
                  type="button"
                  onClick={stopGeneration}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-red-600 px-3 py-2 text-xs font-semibold text-white hover:bg-red-500"
                >
                  <Square className="h-3.5 w-3.5 fill-current" />
                  Stop
                </button>
              )}

              {statusNote && (
                <span className="ml-auto text-xs text-[#6B6A64] dark:text-[#A3A199]">
                  {statusNote}
                </span>
              )}
            </div>

            {error && (
              <div className="rounded-xl border border-red-500/25 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
                {error}
              </div>
            )}
          </div>

          {/* Output Audio Player */}
          {audioUrl && (
            <div className="space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  Output Audio
                  {durationLabel ? (
                    <span className="ml-2 font-normal text-[#8C8A82]">{durationLabel}</span>
                  ) : null}
                </span>
                <a
                  href={audioUrl}
                  download="cosyvoice3-speech.wav"
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-xs font-medium text-[#141413] hover:border-[#D97757] dark:border-[#2E2E2B] dark:text-[#F4F3EE]"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download WAV
                </a>
              </div>
              <WaveformPlayer compact src={audioUrl} height={72} />
            </div>
          )}

          {/* Recent Clips */}
          <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
            <div className="mb-3 flex items-center justify-between">
              <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Recent Clips ({history.length})
              </span>
              <button
                type="button"
                onClick={() => void loadHistory()}
                disabled={historyLoading}
                className="inline-flex items-center gap-1 text-xs text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94]"
              >
                <RefreshCw className={`h-3 w-3 ${historyLoading ? "animate-spin" : ""}`} />
                Refresh
              </button>
            </div>
            {history.length === 0 ? (
              <p className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                No saved clips yet. Click &ldquo;Generate &amp; Save WAV&rdquo; to keep a recording
                here.
              </p>
            ) : (
              <div className="space-y-2">
                {history.map((item) => (
                  <div
                    key={item.id}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] px-3 py-2 text-xs dark:border-[#2A2A27] dark:bg-[#141413]"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-medium text-[#141413] dark:text-[#F4F3EE]">
                        {item.title}
                      </div>
                      <div className="mt-0.5 flex items-center gap-2 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                        <span>{formatTimeAgo(item.createdAtUnixS)}</span>
                        <span>·</span>
                        <span>{formatBytes(item.sizeBytes)}</span>
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          setAudioUrl(`/v1/artifacts/${encodeURIComponent(item.id)}`);
                          setDurationLabel(null);
                        }}
                        className="rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] font-medium hover:border-[#D97757] dark:border-[#2E2E2B]"
                      >
                        Play
                      </button>
                      <a
                        href={`/v1/artifacts/${encodeURIComponent(item.id)}`}
                        download={`cosyvoice3-${item.id.slice(0, 8)}.wav`}
                        className="rounded-lg border border-[#E5E2D9] p-1 text-[#6B6A64] hover:text-[#141413] dark:border-[#2E2E2B]"
                      >
                        <Download className="h-3.5 w-3.5" />
                      </a>
                      <button
                        type="button"
                        onClick={() => void handleDeleteClip(item.id)}
                        className="rounded-lg border border-[#E5E2D9] p-1 text-[#6B6A64] hover:text-red-600 dark:border-[#2E2E2B]"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
