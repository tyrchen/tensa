import {
  AudioLines,
  Cpu,
  Download,
  Loader2,
  Play,
  Plus,
  Radio,
  RefreshCw,
  Square,
  Trash2,
  Upload,
  Wand2,
  X,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { MicRecorder, type RecordedAudioResult } from "../../components/studio/MicRecorder";
import { WaveformPlayer } from "../../components/studio/WaveformPlayer";
import {
  blobToBase64,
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

export interface F5TtsVoiceDto {
  name: string;
  description?: string | null;
  refText: string;
  hasLora: boolean;
  loraRank: number;
  loraAlpha: number;
  refDurationSecs: number;
  loraSizeBytes: number;
  createdAtUnix: number;
  defaultSteps?: number | null;
  defaultCfg?: number | null;
}

const SAMPLE_PROMPTS = [
  {
    label: "中英混读",
    text: "今天我们在本地 GPU 上运行 F5-TTS，配合 BF16 NAX 算子融合和 16 步 EPSS 采样，实现快于实时的中英双语自然语音合成。",
  },
  {
    label: "技术播客",
    text: "在 2026 年的端侧推理架构里，把权重压缩到 BF16 并配合零转置 RoPE，可以让延迟直接降低 85% 以上。",
  },
  {
    label: "English Demo",
    text: "Running F5-TTS locally on Apple Silicon with fused BF16 tensor cores and LoRA voice adapters delivers natural studio-grade speech faster than real time.",
  },
];

interface F5TtsWorkbenchProps {
  modelId?: string;
  voices: F5TtsVoiceDto[];
  onRefreshVoices: () => Promise<void>;
  onModelActivity: () => void;
}

export function F5TtsWorkbench({
  modelId,
  voices,
  onRefreshVoices,
  onModelActivity,
}: F5TtsWorkbenchProps) {
  const [text, setText] = useState(SAMPLE_PROMPTS[0].text);
  const [selectedVoice, setSelectedVoice] = useState<string>("");

  // One-shot zero-shot reference inputs when no saved voice is selected
  const [inlineRefB64, setInlineRefB64] = useState<string | null>(null);
  const [inlineRefName, setInlineRefName] = useState("");
  const [inlineRefText, setInlineRefText] = useState("");

  // New / Import voice + LoRA drawer state
  const [showNewVoice, setShowNewVoice] = useState(false);
  const [newName, setNewName] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [newRefText, setNewRefText] = useState("");
  const [newRefB64, setNewRefB64] = useState<string | null>(null);
  const [newRefLabel, setNewRefLabel] = useState("");
  const [newLoraB64, setNewLoraB64] = useState<string | null>(null);
  const [newLoraLabel, setNewLoraLabel] = useState("");
  const [newLoraRank, setNewLoraRank] = useState(16);
  const [newLoraAlpha, setNewLoraAlpha] = useState(32);
  const [savingVoice, setSavingVoice] = useState(false);

  // Synthesis parameters (fast BF16 NAX + EPSS + streaming auto-chunk default)
  const [steps, setSteps] = useState(16);
  const [useEpss, setUseEpss] = useState(true);
  const [cfg, setCfg] = useState(2.0);
  const [speed, setSpeed] = useState(1.0);
  const [sway, setSway] = useState(-1.0);
  const [seedInput, setSeedInput] = useState("42");
  const [streamAudio, setStreamAudio] = useState(true);
  const [autoChunk, setAutoChunk] = useState(true);
  const [cfgSkipTail, setCfgSkipTail] = useState(4);
  const [teaCacheThresh, setTeaCacheThresh] = useState(0.0);

  const [busy, setBusy] = useState(false);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [summaryMeta, setSummaryMeta] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const inlineRefInputRef = useRef<HTMLInputElement | null>(null);
  const newRefInputRef = useRef<HTMLInputElement | null>(null);
  const newLoraInputRef = useRef<HTMLInputElement | null>(null);
  const streamPlayerRef = useRef<StreamingPcmPlayer | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const hasAutoSelectedRef = useRef(false);

  const applyVoiceDefaults = useCallback((voice: F5TtsVoiceDto | undefined) => {
    if (!voice) return;
    if (typeof voice.defaultSteps === "number" && voice.defaultSteps >= 1) {
      setSteps(voice.defaultSteps);
      setCfgSkipTail(voice.defaultSteps <= 8 ? 0 : Math.floor(voice.defaultSteps / 4));
    } else {
      setSteps(16);
      setCfgSkipTail(4);
    }
    if (typeof voice.defaultCfg === "number" && voice.defaultCfg >= 0) {
      setCfg(voice.defaultCfg);
      if (voice.defaultCfg <= 0.01) setCfgSkipTail(0);
    } else {
      setCfg(2.0);
    }
  }, []);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      streamPlayerRef.current?.dispose();
    };
  }, []);

  useEffect(() => {
    if (!hasAutoSelectedRef.current && voices.length > 0) {
      hasAutoSelectedRef.current = true;
      setSelectedVoice(voices[0].name);
      applyVoiceDefaults(voices[0]);
    } else if (selectedVoice && !voices.some((v) => v.name === selectedVoice)) {
      const next = voices[0];
      setSelectedVoice(next?.name ?? "");
      applyVoiceDefaults(next);
    }
  }, [voices, selectedVoice, applyVoiceDefaults]);

  const refreshHistory = useCallback(async () => {
    const items = await fetchHistory("tts", 30);
    setHistory(
      items.filter((i) => {
        const eng = (i.metadata as Record<string, unknown> | undefined)?.engine;
        return eng === "f5tts" || i.modelId.toLowerCase().includes("f5");
      }),
    );
  }, []);

  useEffect(() => {
    void refreshHistory();
  }, [refreshHistory]);

  const handleDecodeAudioUpload = async (
    file: File,
    onDone: (b64: string, label: string) => void,
  ) => {
    setError(null);
    try {
      const decoded = await decodeAudioFileToWav(file);
      onDone(
        decoded.base64,
        `${file.name} (${decoded.durationSecs.toFixed(1)}s · ${formatBytes(decoded.wavBlob.size)})`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleNewVoiceMicRecorded = (res: RecordedAudioResult) => {
    setError(null);
    setNewRefB64(res.base64);
    setNewRefLabel(`Mic recording (${res.durationSecs.toFixed(1)}s)`);
  };

  const handleLoraUpload = async (file: File) => {
    setError(null);
    if (!file.name.endsWith(".safetensors")) {
      setError("LoRA file must be a .safetensors adapter trained with tensa-f5-tts.");
      return;
    }
    try {
      const b64 = await blobToBase64(file);
      setNewLoraB64(b64);
      setNewLoraLabel(`${file.name} (${formatBytes(file.size)})`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSaveVoice = async () => {
    setError(null);
    const name = newName.trim();
    if (!name) {
      setError("Voice name is required (ASCII letters, digits, _ or -).");
      return;
    }
    if (!newRefB64) {
      setError("Please upload or record a reference WAV clip (3–12s clean speech).");
      return;
    }
    if (!newRefText.trim()) {
      setError("Please enter the verbatim transcript of the reference audio.");
      return;
    }
    setSavingVoice(true);
    try {
      const resp = await fetch("/v1/audio/f5tts/voices", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          description: newDesc.trim() || undefined,
          refText: newRefText.trim(),
          refAudioBase64: newRefB64,
          loraBase64: newLoraB64 || undefined,
          loraRank: newLoraRank,
          loraAlpha: newLoraAlpha,
        }),
      });
      if (!resp.ok) {
        const body = await resp.text();
        throw new Error(body || `Save failed (${resp.status})`);
      }
      await onRefreshVoices();
      setSelectedVoice(name);
      setShowNewVoice(false);
      setNewName("");
      setNewDesc("");
      setNewRefText("");
      setNewRefB64(null);
      setNewRefLabel("");
      setNewLoraB64(null);
      setNewLoraLabel("");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingVoice(false);
    }
  };

  const handleDeleteVoice = async (name: string) => {
    setError(null);
    try {
      const resp = await fetch(`/v1/audio/f5tts/voices/${encodeURIComponent(name)}`, {
        method: "DELETE",
      });
      if (!resp.ok) {
        throw new Error(`Failed to delete voice (${resp.status})`);
      }
      if (selectedVoice === name) {
        setSelectedVoice("");
      }
      await onRefreshVoices();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
    streamPlayerRef.current?.stopPlayback();
    setBusy(false);
  };

  const handleSynthesize = async () => {
    setError(null);
    const trimmed = text.trim();
    if (!trimmed) {
      setError("Please enter text to synthesize.");
      return;
    }
    if (!selectedVoice && (!inlineRefB64 || !inlineRefText.trim())) {
      setError(
        "Select a saved F5-TTS voice/LoRA profile, or upload a one-shot reference WAV + transcript.",
      );
      return;
    }
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setBusy(true);
    const t0 = performance.now();
    try {
      const parsedSeed = Number.parseInt(seedInput.trim(), 10);
      const effectiveCfgSkip = cfg > 0.01 ? cfgSkipTail : 0;
      const body: Record<string, unknown> = {
        model: modelId ?? "f5-tts",
        input: trimmed,
        responseFormat: streamAudio ? "pcm" : "wav",
        stream: streamAudio,
        autoChunk,
        inferenceTimesteps: steps,
        useEpss,
        cfgValue: cfg,
        cfgSkipTail: effectiveCfgSkip,
        teaCacheThresh,
        speed,
        sway,
        seed: Number.isFinite(parsedSeed) && parsedSeed >= 0 ? parsedSeed : 42,
      };
      if (selectedVoice) {
        body.voice = selectedVoice;
      } else {
        body.refAudioBase64 = inlineRefB64;
        body.refText = inlineRefText.trim();
      }
      const resp = await fetch("/v1/audio/speech", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify(body),
      });
      if (!resp.ok) {
        const msg = await resp.text();
        throw new Error(msg || `Synthesis failed (${resp.status})`);
      }

      if (streamAudio && resp.body) {
        const sr = Number(resp.headers.get("x-audio-sample-rate") || "24000");
        streamPlayerRef.current?.dispose();
        const player = createStreamingPcmPlayer(sr, true);
        streamPlayerRef.current = player;

        const reader = resp.body.getReader();
        let firstChunkMs: number | null = null;
        let totalBytes = 0;

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            if (firstChunkMs === null) {
              firstChunkMs = performance.now() - t0;
              setSummaryMeta(
                `Playing live · TTFA ${(firstChunkMs / 1000).toFixed(2)}s · ${steps} steps`,
              );
            }
            totalBytes += value.byteLength;
            player.pushPcm16(value, sr);
          }
        }

        const wavBlob = player.finishToWav();
        const url = URL.createObjectURL(wavBlob);
        setAudioUrl((prev) => {
          if (prev?.startsWith("blob:")) URL.revokeObjectURL(prev);
          return url;
        });
        const durationS = totalBytes / (2 * sr);
        const totalMs = performance.now() - t0;
        const rtf = durationS > 0 ? totalMs / 1000 / durationS : 0;
        const parts = [
          "24 kHz · BF16 NAX Stream",
          `${steps} steps${useEpss ? " EPSS" : ""}`,
          firstChunkMs !== null ? `TTFA ${(firstChunkMs / 1000).toFixed(2)}s` : null,
          durationS > 0 ? `${durationS.toFixed(2)}s audio` : null,
          `${(totalMs / 1000).toFixed(2)}s total`,
          rtf > 0 ? `RTF ${rtf.toFixed(2)}x` : null,
        ].filter(Boolean);
        setSummaryMeta(parts.join(" · "));
        onModelActivity();
        await refreshHistory();
      } else {
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        setAudioUrl((prev) => {
          if (prev?.startsWith("blob:")) URL.revokeObjectURL(prev);
          return url;
        });
        const durMs = Number(resp.headers.get("x-tensa-duration-ms") ?? "0");
        const elapsedMs = Number(resp.headers.get("x-tensa-elapsed-ms") ?? "0");
        const rtf = resp.headers.get("x-tensa-rtf");
        const chunksHdr = resp.headers.get("x-tensa-chunks");
        const parts = [
          "24 kHz · BF16 NAX",
          `${steps} steps${useEpss ? " EPSS" : ""}`,
          chunksHdr && Number(chunksHdr) > 1 ? `${chunksHdr} chunks` : null,
          durMs > 0 ? `${(durMs / 1000).toFixed(2)}s audio` : null,
          elapsedMs > 0 ? `${(elapsedMs / 1000).toFixed(2)}s gen` : null,
          rtf ? `RTF ${rtf}x` : null,
        ].filter(Boolean);
        setSummaryMeta(parts.join(" · "));
        onModelActivity();
        await refreshHistory();
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setBusy(false);
    }
  };

  const activeVoiceObj = voices.find((v) => v.name === selectedVoice);

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 flex-col lg:flex-row overflow-hidden">
      {/* Main Synthesis & Voice/LoRA Panel */}
      <div className="flex-1 min-w-0 overflow-y-auto p-5 space-y-5">
        {!modelId && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-800 dark:text-amber-200">
            F5-TTS model is not detected on this daemon. Cache{" "}
            <code className="font-mono">SWivid/F5-TTS</code> (<code>model_1250000.safetensors</code>{" "}
            + <code>vocab.txt</code>) and{" "}
            <code className="font-mono">charactr/vocos-mel-24khz</code>, or pass{" "}
            <code className="font-mono">--f5tts-model-dir</code> to <code>tensa serve</code>.
          </div>
        )}

        {error && (
          <div className="flex items-start justify-between gap-3 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-700 dark:text-red-300">
            <span className="break-all">{error}</span>
            <button
              type="button"
              onClick={() => setError(null)}
              className="shrink-0 opacity-70 hover:opacity-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Voice & LoRA Library Card */}
        <section className="rounded-2xl border border-[#E5E2D9] bg-white p-4 shadow-2xs dark:border-[#2A2A27] dark:bg-[#1B1B19] space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[#D97757]" />
              <h2 className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Voice Profiles &amp; LoRA Adapters
              </h2>
              <span className="rounded-full bg-[#F5F3EC] px-2 py-0.5 text-[11px] font-medium text-[#6B6A64] dark:bg-[#262624] dark:text-[#9E9C94]">
                {voices.length} saved
              </span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void onRefreshVoices()}
                className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-xs text-[#6B6A64] hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:text-[#9E9C94] dark:hover:bg-[#262624]"
              >
                <RefreshCw className="h-3 w-3" />
                Refresh
              </button>
              <button
                type="button"
                onClick={() => setShowNewVoice((v) => !v)}
                className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-3 py-1 text-xs font-medium text-white hover:bg-[#C66545]"
              >
                <Plus className="h-3.5 w-3.5" />
                {showNewVoice ? "Close Form" : "Add Voice / Import LoRA"}
              </button>
            </div>
          </div>

          {/* Saved Voices Grid */}
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-3">
            <button
              type="button"
              onClick={() => setSelectedVoice("")}
              className={`flex flex-col items-start rounded-xl border p-3 text-left transition ${
                selectedVoice === ""
                  ? "border-[#D97757] bg-[#D97757]/8 dark:bg-[#D97757]/12"
                  : "border-[#E5E2D9] hover:border-[#D97757]/50 dark:border-[#2E2E2B]"
              }`}
            >
              <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                One-Shot Zero-Shot
              </span>
              <span className="mt-0.5 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Upload a temporary reference WAV + transcript without saving
              </span>
            </button>

            {voices.map((v) => (
              <div
                key={v.name}
                className={`flex flex-col justify-between rounded-xl border p-3 transition ${
                  selectedVoice === v.name
                    ? "border-[#D97757] bg-[#D97757]/8 dark:bg-[#D97757]/12"
                    : "border-[#E5E2D9] hover:border-[#D97757]/50 dark:border-[#2E2E2B]"
                }`}
              >
                <button
                  type="button"
                  onClick={() => {
                    setSelectedVoice(v.name);
                    applyVoiceDefaults(v);
                  }}
                  className="w-full text-left"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                      {v.name}
                    </span>
                    <div className="flex shrink-0 items-center gap-1">
                      {typeof v.defaultSteps === "number" && v.defaultSteps <= 8 && (
                        <span className="inline-flex items-center gap-0.5 rounded-md bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] font-medium text-amber-700 dark:text-amber-300">
                          <Zap className="h-2.5 w-2.5" />
                          {v.defaultSteps}-step
                        </span>
                      )}
                      {v.hasLora ? (
                        <span className="rounded-md bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                          LoRA r{v.loraRank}
                        </span>
                      ) : (
                        <span className="rounded-md bg-[#F5F3EC] px-1.5 py-0.5 text-[10px] text-[#6B6A64] dark:bg-[#262624] dark:text-[#9E9C94]">
                          Zero-Shot
                        </span>
                      )}
                    </div>
                  </div>
                  <p className="mt-1 line-clamp-2 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                    {v.refText}
                  </p>
                </button>
                <div className="mt-2 flex items-center justify-between text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                  <span>
                    {v.refDurationSecs.toFixed(1)}s ref
                    {v.hasLora ? ` · ${formatBytes(v.loraSizeBytes)}` : ""}
                  </span>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      title="Preview reference audio"
                      onClick={() =>
                        setPreviewUrl(
                          `/v1/audio/f5tts/voices/${encodeURIComponent(v.name)}/audio?t=${Date.now()}`,
                        )
                      }
                      className="rounded p-1 hover:bg-[#F5F3EC] dark:hover:bg-[#262624]"
                    >
                      <Play className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      title="Delete voice profile"
                      onClick={() => void handleDeleteVoice(v.name)}
                      className="rounded p-1 text-red-600 hover:bg-red-500/10 dark:text-red-400"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>

          {previewUrl && (
            <div className="flex items-center gap-3 rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] px-3 py-2 dark:border-[#2E2E2B] dark:bg-[#141413]">
              <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                Ref preview:
              </span>
              <audio src={previewUrl} controls autoPlay className="h-7 flex-1" />
              <button
                type="button"
                onClick={() => setPreviewUrl(null)}
                className="text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {/* Add Voice / Import LoRA Form */}
          {showNewVoice && (
            <div className="rounded-xl border border-[#D97757]/30 bg-[#FAF9F5] p-4 space-y-3 dark:bg-[#141413]">
              <h3 className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Save F5-TTS Voice Profile (Reference Audio + Optional LoRA .safetensors)
              </h3>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    Voice ID (<code>[A-Za-z0-9_-]</code>)
                  </label>
                  <input
                    type="text"
                    value={newName}
                    onChange={(e) => setNewName(e.target.value)}
                    placeholder="e.g. speaker_main"
                    className="mt-1 w-full rounded-lg border border-[#E5E2D9] bg-white px-3 py-1.5 text-xs text-[#141413] dark:border-[#2E2E2B] dark:bg-[#1B1B19] dark:text-[#F4F3EE]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    Description (optional)
                  </label>
                  <input
                    type="text"
                    value={newDesc}
                    onChange={(e) => setNewDesc(e.target.value)}
                    placeholder="e.g. Bilingual LoRA r16"
                    className="mt-1 w-full rounded-lg border border-[#E5E2D9] bg-white px-3 py-1.5 text-xs text-[#141413] dark:border-[#2E2E2B] dark:bg-[#1B1B19] dark:text-[#F4F3EE]"
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <input
                  ref={newRefInputRef}
                  type="file"
                  accept="audio/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      void handleDecodeAudioUpload(f, (b64, label) => {
                        setNewRefB64(b64);
                        setNewRefLabel(label);
                      });
                    }
                  }}
                />
                <button
                  type="button"
                  onClick={() => newRefInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E2D9] bg-white px-3 py-1.5 text-xs font-medium text-[#141413] hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1B1B19] dark:text-[#F4F3EE]"
                >
                  <Upload className="h-3.5 w-3.5" />
                  Upload Reference Audio
                </button>
                <MicRecorder
                  rawFidelity
                  onRecorded={handleNewVoiceMicRecorded}
                  onError={(m) => setError(m)}
                  startLabel="Record Reference"
                  stopLabel="Stop Recording"
                />
                {newRefLabel && (
                  <span className="text-[11px] text-emerald-700 dark:text-emerald-300">
                    ✓ {newRefLabel}
                  </span>
                )}
              </div>

              <div>
                <label className="block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                  Exact Reference Transcript (required by F5-TTS prompt conditioning)
                </label>
                <textarea
                  rows={2}
                  value={newRefText}
                  onChange={(e) => setNewRefText(e.target.value)}
                  placeholder="Verbatim text spoken in the reference WAV..."
                  className="mt-1 w-full rounded-lg border border-[#E5E2D9] bg-white px-3 py-1.5 text-xs text-[#141413] dark:border-[#2E2E2B] dark:bg-[#1B1B19] dark:text-[#F4F3EE]"
                />
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-4 items-end">
                <div className="sm:col-span-2">
                  <label className="block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    Optional LoRA Adapter (<code>.safetensors</code>)
                  </label>
                  <div className="mt-1 flex items-center gap-2">
                    <input
                      ref={newLoraInputRef}
                      type="file"
                      accept=".safetensors"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) void handleLoraUpload(f);
                      }}
                    />
                    <button
                      type="button"
                      onClick={() => newLoraInputRef.current?.click()}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E2D9] bg-white px-3 py-1.5 text-xs font-medium text-[#141413] hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1B1B19] dark:text-[#F4F3EE]"
                    >
                      <Upload className="h-3.5 w-3.5" />
                      Attach LoRA
                    </button>
                    {newLoraLabel && (
                      <span className="truncate text-[11px] text-emerald-700 dark:text-emerald-300">
                        ✓ {newLoraLabel}
                      </span>
                    )}
                  </div>
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    LoRA Rank
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={128}
                    value={newLoraRank}
                    onChange={(e) => setNewLoraRank(Number(e.target.value) || 16)}
                    className="mt-1 w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs text-[#141413] dark:border-[#2E2E2B] dark:bg-[#1B1B19] dark:text-[#F4F3EE]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    LoRA Alpha
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={256}
                    step={1}
                    value={newLoraAlpha}
                    onChange={(e) => setNewLoraAlpha(Number(e.target.value) || 32)}
                    className="mt-1 w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs text-[#141413] dark:border-[#2E2E2B] dark:bg-[#1B1B19] dark:text-[#F4F3EE]"
                  />
                </div>
              </div>

              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowNewVoice(false)}
                  className="rounded-lg border border-[#E5E2D9] px-3 py-1.5 text-xs text-[#6B6A64] dark:border-[#2E2E2B] dark:text-[#9E9C94]"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={savingVoice}
                  onClick={() => void handleSaveVoice()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#D97757] px-4 py-1.5 text-xs font-medium text-white hover:bg-[#C66545] disabled:opacity-50"
                >
                  {savingVoice && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  Save Voice Profile
                </button>
              </div>
            </div>
          )}

          {/* One-Shot Inline Reference Upload when no saved voice selected */}
          {!selectedVoice && (
            <div className="rounded-xl border border-dashed border-[#E5E2D9] bg-[#FAF9F5] p-3 space-y-2.5 dark:border-[#2E2E2B] dark:bg-[#141413]">
              <div className="flex flex-wrap items-center gap-2">
                <input
                  ref={inlineRefInputRef}
                  type="file"
                  accept="audio/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      void handleDecodeAudioUpload(f, (b64, label) => {
                        setInlineRefB64(b64);
                        setInlineRefName(label);
                      });
                    }
                  }}
                />
                <button
                  type="button"
                  onClick={() => inlineRefInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E2D9] bg-white px-3 py-1.5 text-xs font-medium text-[#141413] hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1B1B19] dark:text-[#F4F3EE]"
                >
                  <Upload className="h-3.5 w-3.5" />
                  Upload One-Shot Reference WAV
                </button>
                {inlineRefName && (
                  <span className="text-[11px] text-emerald-700 dark:text-emerald-300">
                    ✓ {inlineRefName}
                  </span>
                )}
              </div>
              <input
                type="text"
                value={inlineRefText}
                onChange={(e) => setInlineRefText(e.target.value)}
                placeholder="Exact transcript of the uploaded reference WAV..."
                className="w-full rounded-lg border border-[#E5E2D9] bg-white px-3 py-1.5 text-xs text-[#141413] dark:border-[#2E2E2B] dark:bg-[#1B1B19] dark:text-[#F4F3EE]"
              />
            </div>
          )}
        </section>

        {/* Synthesis Input & Controls Card */}
        <section className="rounded-2xl border border-[#E5E2D9] bg-white p-4 shadow-2xs dark:border-[#2A2A27] dark:bg-[#1B1B19] space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <AudioLines className="h-4 w-4 text-[#D97757]" />
              <h2 className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Text to Speech
              </h2>
              {activeVoiceObj && (
                <span className="rounded-md bg-[#F5F3EC] px-2 py-0.5 text-[11px] text-[#6B6A64] dark:bg-[#262624] dark:text-[#9E9C94]">
                  Active: <strong>{activeVoiceObj.name}</strong>
                  {activeVoiceObj.hasLora ? ` (LoRA r${activeVoiceObj.loraRank})` : " (Zero-Shot)"}
                </span>
              )}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {SAMPLE_PROMPTS.map((sp) => (
                <button
                  key={sp.label}
                  type="button"
                  onClick={() => setText(sp.text)}
                  className="rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] text-[#6B6A64] hover:border-[#D97757] hover:text-[#141413] dark:border-[#2E2E2B] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
                >
                  {sp.label}
                </button>
              ))}
            </div>
          </div>

          <textarea
            rows={4}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Enter Chinese, English, or mixed bilingual text..."
            className="w-full rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3 text-sm text-[#141413] focus:border-[#D97757] focus:outline-none dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
          />

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <div>
              <label className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Steps ({steps})
              </label>
              <input
                type="range"
                min={4}
                max={32}
                step={1}
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
                className="mt-1 w-full accent-[#D97757]"
              />
            </div>
            <div>
              <label className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                CFG ({cfg.toFixed(1)})
              </label>
              <input
                type="range"
                min={0.0}
                max={4.0}
                step={0.1}
                value={cfg}
                onChange={(e) => setCfg(Number(e.target.value))}
                className="mt-1 w-full accent-[#D97757]"
              />
            </div>
            <div>
              <label className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Speed ({speed.toFixed(2)}x)
              </label>
              <input
                type="range"
                min={0.7}
                max={1.4}
                step={0.05}
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
                className="mt-1 w-full accent-[#D97757]"
              />
            </div>
            <div>
              <label className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Tail CFG-Skip ({cfgSkipTail})
              </label>
              <input
                type="range"
                min={0}
                max={8}
                step={1}
                value={cfgSkipTail}
                onChange={(e) => setCfgSkipTail(Number(e.target.value))}
                className="mt-1 w-full accent-[#D97757]"
              />
            </div>
            <div>
              <label className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                TeaCache ({teaCacheThresh > 0 ? teaCacheThresh.toFixed(2) : "Off"})
              </label>
              <input
                type="range"
                min={0.0}
                max={0.25}
                step={0.01}
                value={teaCacheThresh}
                onChange={(e) => setTeaCacheThresh(Number(e.target.value))}
                className="mt-1 w-full accent-[#D97757]"
              />
            </div>
            <div>
              <label className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Sway / Seed
              </label>
              <div className="mt-1 flex items-center gap-1.5">
                <input
                  type="number"
                  min={-1.0}
                  max={1.0}
                  step={0.1}
                  value={sway}
                  onChange={(e) => setSway(Number(e.target.value))}
                  className="w-16 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-1.5 py-1 text-xs font-mono text-[#141413] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
                />
                <input
                  type="text"
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                  className="min-w-0 flex-1 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-1 text-xs font-mono text-[#141413] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
                />
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs text-[#141413] dark:text-[#F4F3EE]">
            <label className="inline-flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={streamAudio}
                onChange={(e) => setStreamAudio(e.target.checked)}
                className="accent-[#D97757]"
              />
              <Radio className="h-3.5 w-3.5 text-[#D97757]" />
              Stream Playback (low TTFA)
            </label>
            <label className="inline-flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={autoChunk}
                onChange={(e) => setAutoChunk(e.target.checked)}
                className="accent-[#D97757]"
              />
              Auto-Chunk Sentences
            </label>
            <label className="inline-flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={useEpss}
                onChange={(e) => setUseEpss(e.target.checked)}
                className="accent-[#D97757]"
              />
              EPSS Schedule
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <div className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              {summaryMeta ??
                "BF16 NAX SDPA + GroupedConv1d (~680 MB VRAM) · Streaming Auto-Chunk"}
            </div>
            <div className="flex items-center gap-2">
              {busy && (
                <button
                  type="button"
                  onClick={handleStop}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-red-500/40 px-3 py-2 text-xs font-medium text-red-600 hover:bg-red-500/10 dark:text-red-400"
                >
                  <Square className="h-3.5 w-3.5" />
                  Stop
                </button>
              )}
              <button
                type="button"
                disabled={busy || !modelId}
                onClick={() => void handleSynthesize()}
                className="inline-flex items-center gap-2 rounded-xl bg-[#D97757] px-5 py-2 text-xs font-semibold text-white shadow-xs hover:bg-[#C66545] disabled:opacity-50"
              >
                {busy ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Wand2 className="h-4 w-4" />
                )}
                {busy ? "Synthesizing…" : "Generate Speech"}
              </button>
            </div>
          </div>

          {audioUrl && (
            <div className="pt-2">
              <WaveformPlayer
                compact
                src={audioUrl}
                height={76}
                extraControls={
                  <a
                    href={audioUrl}
                    download={`f5tts-${selectedVoice || "zeroshot"}.wav`}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] font-medium text-[#141413] hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:text-[#F4F3EE] dark:hover:bg-[#262624]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    WAV
                  </a>
                }
              />
            </div>
          )}
        </section>
      </div>

      {/* Right History Sidebar */}
      <aside className="flex w-full shrink-0 flex-col border-t border-[#E5E2D9] bg-white/70 lg:w-80 xl:w-96 lg:border-l lg:border-t-0 dark:border-[#2A2A27] dark:bg-[#181816]/90">
        <div className="flex items-center justify-between border-b border-[#E5E2D9] px-4 py-3 dark:border-[#2A2A27]">
          <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
            F5-TTS History ({history.length})
          </span>
          <button
            type="button"
            onClick={() => void refreshHistory()}
            className="rounded p-1 text-[#6B6A64] hover:bg-[#F5F3EC] dark:text-[#9E9C94] dark:hover:bg-[#262624]"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-3 space-y-2">
          {history.length === 0 ? (
            <p className="py-8 text-center text-xs text-[#6B6A64] dark:text-[#9E9C94]">
              No F5-TTS clips generated yet.
            </p>
          ) : (
            history.map((item) => {
              const meta = (item.metadata ?? {}) as Record<string, unknown>;
              const rtfVal = typeof meta.rtf === "number" ? `RTF ${meta.rtf.toFixed(2)}x` : null;
              const voiceVal = typeof meta.voice === "string" ? meta.voice : "zero-shot";
              return (
                <div
                  key={item.id}
                  className="rounded-xl border border-[#E5E2D9] bg-white p-3 text-xs dark:border-[#2A2A27] dark:bg-[#1B1B19]"
                >
                  <p className="line-clamp-2 text-[#141413] dark:text-[#F4F3EE]">
                    {item.title}
                  </p>
                  <div className="mt-2 flex items-center justify-between text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                    <span>
                      {voiceVal}
                      {rtfVal ? ` · ${rtfVal}` : ""} · {formatTimeAgo(item.createdAtUnixS)}
                    </span>
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => setAudioUrl(item.url)}
                        className="rounded p-1 hover:bg-[#F5F3EC] dark:hover:bg-[#262624]"
                        title="Load into player"
                      >
                        <Play className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          void deleteArtifact(item.id).then(() => refreshHistory());
                        }}
                        className="rounded p-1 text-red-600 hover:bg-red-500/10 dark:text-red-400"
                        title="Delete clip"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}
