import {
  AudioLines,
  Check,
  Copy,
  Dices,
  Download,
  Loader2,
  Play,
  Radio,
  RefreshCw,
  Square,
  Trash2,
  Upload,
  Waves,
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

const INSTRUCT_PRESETS = [
  { id: "", label: "Default", instruct: "" },
  { id: "podcast", label: "Warm Podcast", instruct: "请用自然温暖的播客主持人语气播报。" },
  { id: "sichuan", label: "四川话", instruct: "请用四川话说这句话。" },
  { id: "cantonese", label: "粤语", instruct: "请用广东话说这句话。" },
  { id: "cheerful", label: "Cheerful", instruct: "请用开心轻快、充满活力的语气说。" },
  { id: "whisper", label: "Whisper", instruct: "请用轻声细语、温柔舒缓的语气说。" },
  { id: "fast", label: "Fast Pace", instruct: "请用较快的语速清晰流畅地朗读。" },
  { id: "__custom__", label: "Custom…", instruct: "" },
];

const SAMPLE_TEXTS = [
  {
    label: "中英混合 & 数字",
    text: "你好，欢迎使用 Tensa 原生语音引擎，当前距离 5.5 米，测试正常！",
  },
  {
    label: "拼音精确纠偏",
    text: "他行[x][ing2]走在银行[h][ang2]门口，用本地 GPU 实时合成 24 kHz 语音。",
  },
  {
    label: "English Bilingual",
    text: "Welcome to Tensa Fun-CosyVoice 3.0 running natively on GPU with real-time 24 kHz bi-streaming synthesis.",
  },
];

interface SynthMetrics {
  rtf?: string;
  ttfaMs?: string;
  elapsedMs?: string;
  durationSecs?: string;
  tokens?: string;
  peakMb?: string;
}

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
  const [instructPreset, setInstructPreset] = useState("");
  const [customInstruct, setCustomInstruct] = useState("");
  const [streaming, setStreaming] = useState(true);
  const [topK, setTopK] = useState(25);
  const [seed, setSeed] = useState(1986);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<SynthMetrics | null>(null);
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const streamPlayerRef = useRef<StreamingPcmPlayer | null>(null);

  const activeModelId = modelId ?? "cosyvoice3-8bit";

  const activeInstruct = useMemo(() => {
    if (instructPreset === "__custom__") return customInstruct.trim();
    const found = INSTRUCT_PRESETS.find((p) => p.id === instructPreset);
    return found?.instruct ?? "";
  }, [instructPreset, customInstruct]);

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

  const handleUploadRef = async (file: File | null) => {
    if (!file) return;
    setError(null);
    try {
      const decoded = await decodeAudioFileToWav(file);
      setRefAudioBase64(decoded.base64);
      setRefAudioName(file.name);
      setRefAudioSecs(decoded.durationSecs);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to decode reference audio");
    }
  };

  const stopGeneration = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    streamPlayerRef.current?.stopPlayback();
    setBusy(false);
  }, []);

  const handleSynthesize = async () => {
    const trimmed = text.trim();
    if (!trimmed) {
      setError("Enter text to synthesize.");
      return;
    }
    if (!selectedVoice && !refAudioBase64) {
      setError("Select a saved voice or upload a 3–15 s reference audio clip.");
      return;
    }

    stopGeneration();
    setBusy(true);
    setError(null);
    setMetrics(null);

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    const body: Record<string, unknown> = {
      model: activeModelId,
      input: trimmed,
      response_format: streaming ? "pcm" : "wav",
      stream: streaming,
      top_k: topK,
      seed,
    };
    if (selectedVoice) body.voice = selectedVoice;
    if (refAudioBase64) body.ref_audio_base64 = refAudioBase64;
    if (promptText.trim() && !activeInstruct) body.prompt_text = promptText.trim();
    if (activeInstruct) body.instruct = activeInstruct;

    const t0 = performance.now();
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

      if (streaming && resp.body) {
        const srHeader = Number(resp.headers.get("x-audio-sample-rate") || "24000");
        const sr = Number.isFinite(srHeader) && srHeader > 0 ? srHeader : 24000;
        const player = createStreamingPcmPlayer(sr, true);
        streamPlayerRef.current = player;

        const reader = resp.body.getReader();
        let totalBytes = 0;
        let ttfaMs: number | null = null;
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            if (ttfaMs === null) ttfaMs = performance.now() - t0;
            totalBytes += value.byteLength;
            player.pushPcm16(value, sr);
          }
        }
        const elapsedMs = performance.now() - t0;
        const durSecs = totalBytes / (2 * sr);
        const rtf = durSecs > 0 ? elapsedMs / 1000 / durSecs : 0;
        const wavBlob = player.finishToWav();
        setAudioUrl(URL.createObjectURL(wavBlob));
        setMetrics({
          ttfaMs: ttfaMs !== null ? `${Math.round(ttfaMs)}ms` : undefined,
          elapsedMs: `${Math.round(elapsedMs)}ms`,
          durationSecs: `${durSecs.toFixed(2)}s`,
          rtf: rtf > 0 ? `${rtf.toFixed(3)}×` : undefined,
        });
      } else {
        const blob = await resp.blob();
        const elapsedMs = performance.now() - t0;
        const rtfH = resp.headers.get("x-cosyvoice3-rtf");
        const durH = resp.headers.get("x-cosyvoice3-duration-secs");
        const elH = resp.headers.get("x-tensa-elapsed-ms");
        const tokH = resp.headers.get("x-cosyvoice3-tokens");
        const peakH = resp.headers.get("x-cosyvoice3-peak-memory-mb");
        setAudioUrl(URL.createObjectURL(blob));
        setMetrics({
          rtf: rtfH ? `${rtfH}×` : undefined,
          durationSecs: durH ? `${durH}s` : undefined,
          elapsedMs: elH ? `${elH}ms` : `${Math.round(elapsedMs)}ms`,
          tokens: tokH ?? undefined,
          peakMb: peakH ? `${(Number(peakH) / 1024).toFixed(2)} GB` : undefined,
        });
        void loadHistory();
      }
      onModelActivity();
    } catch (err) {
      if ((err as { name?: string })?.name !== "AbortError") {
        setError(err instanceof Error ? err.message : "CosyVoice3 synthesis failed");
      }
    } finally {
      abortRef.current = null;
      setBusy(false);
    }
  };

  const cliPreview = useMemo(() => {
    const payload: Record<string, unknown> = {
      model: activeModelId,
      input: text.trim().slice(0, 80) || "你好，欢迎使用 Tensa",
      stream: streaming,
      response_format: streaming ? "pcm" : "wav",
    };
    if (selectedVoice) payload.voice = selectedVoice;
    if (activeInstruct) payload.instruct = activeInstruct;
    return `curl -X POST http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" -d '${JSON.stringify(payload)}' -o out.${streaming ? "pcm" : "wav"}`;
  }, [activeModelId, text, streaming, selectedVoice, activeInstruct]);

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
    <div className="flex min-h-0 w-full flex-1 flex-col overflow-hidden bg-[#FAF9F5] dark:bg-[#141413]">
      {/* Sub-header banner */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[#E5E2D9] bg-[#F5F3EC]/80 px-5 py-2 dark:border-[#2A2A27] dark:bg-[#161614]/80">
        <div className="flex items-center gap-2 text-xs text-[#55544E] dark:text-[#A8A69E]">
          <Waves className="h-3.5 w-3.5 text-[#D97757]" />
          <span className="font-medium text-[#141413] dark:text-[#F4F3EE]">Fun-CosyVoice 3.0</span>
          <span className="opacity-70">
            · Native 24 kHz Bi-Streaming · RL Post-Trained LM · Zero-Shot / Cross-Lingual / Instruct
          </span>
        </div>
        <div className="font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
          model: {activeModelId}
        </div>
      </div>

      {/* Main full-width 2-column workbench */}
      <div className="flex min-h-0 w-full flex-1 flex-col overflow-y-auto lg:flex-row lg:overflow-hidden">
        {/* Left column: Voice, Reference Audio, Instruct & Sampling */}
        <aside className="flex w-full shrink-0 flex-col gap-4 border-b border-[#E5E2D9] bg-white/70 p-5 dark:border-[#2A2A27] dark:bg-[#181816]/80 lg:w-96 lg:overflow-y-auto lg:border-r lg:border-b-0">
          {/* Voice selector */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <label className="text-xs font-semibold uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                Speaker Voice
              </label>
              <button
                type="button"
                onClick={onRefreshVoices}
                className="inline-flex items-center gap-1 text-[11px] text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
              >
                <RefreshCw className="h-3 w-3" />
                Refresh
              </button>
            </div>
            <select
              value={selectedVoice}
              onChange={(e) => setSelectedVoice(e.target.value)}
              className="w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-sm text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
            >
              <option value="">Use uploaded reference audio below</option>
              {savedVoices.map((v) => (
                <option key={v.name} value={v.name}>
                  {v.name}
                  {v.durationSecs ? ` (${v.durationSecs.toFixed(1)}s)` : ""}
                </option>
              ))}
            </select>
          </div>

          {/* Ad-hoc reference audio upload */}
          <div className="space-y-2 rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3.5 dark:border-[#2A2A27] dark:bg-[#141413]">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                Reference Clip (3–15 s)
              </span>
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1 text-xs font-medium text-[#141413] hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C] dark:text-[#F4F3EE]">
                <Upload className="h-3 w-3" />
                Upload Audio
                <input
                  type="file"
                  accept="audio/*"
                  className="hidden"
                  onChange={(e) => void handleUploadRef(e.target.files?.[0] ?? null)}
                />
              </label>
            </div>
            {refAudioName ? (
              <div className="flex items-center justify-between rounded-lg bg-emerald-500/10 px-2.5 py-1.5 text-xs text-emerald-700 dark:text-emerald-300">
                <span className="truncate">
                  {refAudioName}
                  {refAudioSecs !== null ? ` · ${refAudioSecs.toFixed(1)}s` : ""}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setRefAudioBase64(null);
                    setRefAudioName(null);
                    setRefAudioSecs(null);
                  }}
                  className="ml-2 text-[11px] underline"
                >
                  Clear
                </button>
              </div>
            ) : (
              <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Optional when a saved voice is selected. Automatically cached as <code>.cv3_voice</code>.
              </p>
            )}
            <textarea
              value={promptText}
              onChange={(e) => setPromptText(e.target.value)}
              rows={2}
              placeholder="Reference transcript (fill for Zero-Shot cloning; leave empty for Cross-Lingual / Instruct mode)"
              className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1A1A18] dark:text-[#F4F3EE]"
            />
          </div>

          {/* Instruct style / dialect chips */}
          <div className="space-y-2">
            <label className="text-xs font-semibold uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
              Instruct / Dialect Control
            </label>
            <div className="flex flex-wrap gap-1.5">
              {INSTRUCT_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => setInstructPreset(p.id)}
                  className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                    instructPreset === p.id
                      ? "border-[#D97757] bg-[#D97757]/12 text-[#B85736] dark:text-[#F09A7B]"
                      : "border-[#E5E2D9] bg-white text-[#55544E] hover:border-[#D97757]/60 dark:border-[#2E2E2B] dark:bg-[#1A1A18] dark:text-[#A8A69E]"
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
            {instructPreset === "__custom__" && (
              <input
                type="text"
                value={customInstruct}
                onChange={(e) => setCustomInstruct(e.target.value)}
                placeholder="e.g. 请用广东话快速播报，带一点兴奋感。"
                className="w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
              />
            )}
          </div>

          {/* Streaming & Sampling controls */}
          <div className="space-y-3 rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3.5 dark:border-[#2A2A27] dark:bg-[#141413]">
            <label className="flex cursor-pointer items-center justify-between text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
              <span className="inline-flex items-center gap-1.5">
                <Radio className="h-3.5 w-3.5 text-[#D97757]" />
                24 kHz Live PCM Streaming
              </span>
              <input
                type="checkbox"
                checked={streaming}
                onChange={(e) => setStreaming(e.target.checked)}
                className="h-4 w-4 accent-[#D97757]"
              />
            </label>

            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-[#6B6A64] dark:text-[#9E9C94]">RAS Top-K</span>
                <span className="font-mono font-medium text-[#141413] dark:text-[#F4F3EE]">
                  {topK}
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={100}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full accent-[#D97757]"
              />
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">Seed</span>
              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value) || 0)}
                  className="w-24 rounded-lg border border-[#E5E2D9] bg-white px-2 py-1 font-mono text-xs text-[#141413] dark:border-[#2E2E2B] dark:bg-[#1A1A18] dark:text-[#F4F3EE]"
                />
                <button
                  type="button"
                  onClick={() => setSeed(Math.floor(Math.random() * 100_000))}
                  title="Randomize seed"
                  className="rounded-lg border border-[#E5E2D9] p-1.5 text-[#6B6A64] hover:text-[#141413] dark:border-[#2E2E2B] dark:text-[#9E9C94]"
                >
                  <Dices className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>
        </aside>

        {/* Right column: Text input, Synthesize, Waveform output & History */}
        <div className="flex min-h-0 flex-1 flex-col gap-4 p-5 lg:overflow-y-auto">
          {/* Text input card */}
          <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 shadow-2xs dark:border-[#2A2A27] dark:bg-[#181816]">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <AudioLines className="h-4 w-4 text-[#D97757]" />
                <span className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  Speech Script
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {SAMPLE_TEXTS.map((s) => (
                  <button
                    key={s.label}
                    type="button"
                    onClick={() => setText(s.text)}
                    className="rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-0.5 text-[11px] text-[#55544E] hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#A8A69E]"
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>

            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              rows={5}
              placeholder="Enter Chinese, English, or bilingual text. Inline [pinyin] / [CMU] tags and tags like [laughter] / [breath] are preserved verbatim."
              className="w-full resize-y rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3 text-sm leading-relaxed text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
            />

            <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleSynthesize()}
                  className="inline-flex items-center gap-2 rounded-xl bg-[#D97757] px-4 py-2 text-sm font-semibold text-white shadow-xs transition hover:bg-[#C66545] disabled:opacity-60"
                >
                  {busy ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Play className="h-4 w-4 fill-current" />
                  )}
                  {busy ? "Synthesizing…" : streaming ? "Stream Speech" : "Synthesize WAV"}
                </button>
                {busy && (
                  <button
                    type="button"
                    onClick={stopGeneration}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs font-semibold text-red-700 dark:text-red-300"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" />
                    Stop
                  </button>
                )}
              </div>

              <button
                type="button"
                onClick={() => void handleCopyCmd()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E2D9] px-2.5 py-1.5 text-xs text-[#6B6A64] hover:text-[#141413] dark:border-[#2E2E2B] dark:text-[#9E9C94]"
              >
                {copiedCmd ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                {copiedCmd ? "Copied curl" : "Copy curl"}
              </button>
            </div>

            {error && (
              <div className="mt-3 rounded-xl border border-red-500/25 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
                {error}
              </div>
            )}
          </div>

          {/* Output waveform & telemetry */}
          {audioUrl && (
            <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 shadow-2xs dark:border-[#2A2A27] dark:bg-[#181816]">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                  Output Audio (24 kHz)
                </span>
                <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-[#55544E] dark:text-[#A8A69E]">
                  {metrics?.ttfaMs && (
                    <span className="rounded-md bg-[#F5F3EC] px-2 py-0.5 dark:bg-[#222220]">
                      TTFA {metrics.ttfaMs}
                    </span>
                  )}
                  {metrics?.rtf && (
                    <span className="rounded-md bg-emerald-500/10 px-2 py-0.5 text-emerald-700 dark:text-emerald-300">
                      RTF {metrics.rtf}
                    </span>
                  )}
                  {metrics?.durationSecs && (
                    <span className="rounded-md bg-[#F5F3EC] px-2 py-0.5 dark:bg-[#222220]">
                      Dur {metrics.durationSecs}
                    </span>
                  )}
                  {metrics?.elapsedMs && (
                    <span className="rounded-md bg-[#F5F3EC] px-2 py-0.5 dark:bg-[#222220]">
                      Wall {metrics.elapsedMs}
                    </span>
                  )}
                  {metrics?.tokens && (
                    <span className="rounded-md bg-[#F5F3EC] px-2 py-0.5 dark:bg-[#222220]">
                      {metrics.tokens} tok
                    </span>
                  )}
                  {metrics?.peakMb && (
                    <span className="rounded-md bg-[#F5F3EC] px-2 py-0.5 dark:bg-[#222220]">
                      VRAM {metrics.peakMb}
                    </span>
                  )}
                  <a
                    href={audioUrl}
                    download="cosyvoice3-speech.wav"
                    className="inline-flex items-center gap-1 rounded-md border border-[#E5E2D9] px-2 py-0.5 text-[#141413] hover:border-[#D97757] dark:border-[#2E2E2B] dark:text-[#F4F3EE]"
                  >
                    <Download className="h-3 w-3" />
                    WAV
                  </a>
                </div>
              </div>
              <WaveformPlayer src={audioUrl} height={72} />
            </div>
          )}

          {/* Recent CosyVoice3 clips */}
          <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 shadow-2xs dark:border-[#2A2A27] dark:bg-[#181816]">
            <div className="mb-3 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                Recent CosyVoice3 Clips ({history.length})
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
                No saved CosyVoice3 WAV clips yet. Synthesize with WAV mode to store artifacts here.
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
                        onClick={() => setAudioUrl(`/v1/artifacts/${encodeURIComponent(item.id)}`)}
                        className="rounded-lg border border-[#E5E2D9] px-2 py-1 text-[11px] font-medium hover:border-[#D97757] dark:border-[#2E2E2B]"
                      >
                        Load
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
      </div>
    </div>
  );
}
