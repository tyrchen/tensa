import {
  AudioLines,
  Check,
  ChevronDown,
  Copy,
  Dices,
  Download,
  FolderOutput,
  Layers,
  Loader2,
  Mic,
  Play,
  Plus,
  Radio,
  RefreshCw,
  Scissors,
  Sparkles,
  Square,
  Star,
  Trash2,
  Upload,
  Wand2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { copyTextToClipboard } from "../../clipboard";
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

export interface VoxPreset {
  id: string;
  label: string;
  labelZh: string;
  category: string;
  categoryZh: string;
  instruct: string;
  sampleText: string;
  sampleTextZh: string;
}

export interface SavedVoxVoice {
  name: string;
  description?: string | null;
  instruct?: string | null;
  hasRefAudio?: boolean;
  hasPromptAudio?: boolean;
  promptText?: string | null;
  durationSecs?: number | null;
}

interface DatasetSummary {
  name: string;
  description?: string | null;
  totalClips: number;
  recordedClips: number;
  totalDurationSecs: number;
}

interface ClipAudioMetrics {
  durationSecs: number;
  sampleRate: number;
  peakDbfs: number;
  rmsDbfs: number;
  quality: string;
  warnings?: string[];
}

interface DatasetClip {
  id: string;
  style: string;
  text: string;
  recorded: boolean;
  metrics?: ClipAudioMetrics | null;
}

interface DatasetRecord {
  name: string;
  description?: string | null;
  clips: DatasetClip[];
}

interface DatasetExportSummary {
  exportDir: string;
  totalExported: number;
  trainClips: number;
  valClips: number;
  totalDurationSecs: number;
}

type VoxSubView = "tts" | "clone" | "studio";

const TONE_CHIPS = [
  { id: "", label: "Natural Default", instruct: "" },
  { id: "tech-pod", label: "Tech Podcast", instruct: "calm conversational tech podcast host, clear articulation" },
  { id: "studio-host", label: "Studio Host", instruct: "warm confident studio host, natural pacing" },
  { id: "news", label: "News Anchor", instruct: "crisp authoritative news anchor, steady rhythm" },
  { id: "bedtime", label: "Gentle Story", instruct: "soft gentle bedtime storyteller, unhurried warm tone" },
  { id: "energetic", label: "Energetic", instruct: "upbeat enthusiastic creator, expressive dynamic energy" },
  { id: "whisper", label: "Soft Whisper", instruct: "close intimate soft whisper, calm and delicate" },
  { id: "bilingual", label: "Bilingual Tech", instruct: "clear bilingual technical lecturer, crisp English and Chinese" },
  { id: "assistant", label: "Polite Helper", instruct: "friendly helpful assistant, polite and concise" },
  { id: "intimate", label: "Warm Friendly", instruct: "warm natural friend chatting over coffee" },
  { id: "__custom__", label: "Custom…", instruct: "" },
];

const SAMPLE_TEXTS = [
  {
    label: "Tech Podcast",
    text: "Welcome back to Tensa Local Audio. Today we are running VoxCPM2 completely locally on GPU with real-time 48 kHz streaming synthesis and zero cloud latency.",
  },
  {
    label: "中英混读示例",
    text: "大家好，欢迎来到 Tensa Studio 本地语音工作台。今天我们直接在本地 GPU 上运行 VoxCPM2，实现 48 kHz 高清流式语音合成与零样本声音克隆。",
  },
];

const CLONE_SAMPLE_PROMPT =
  "Hello everyone, this is my natural voice recorded quietly for voice cloning. 大家好，这是我在安静环境下录制的一段自然人声，用于生成清晰稳定的克隆音色。";

const STYLE_TIPS: Record<string, string> = {
  natural: "Speak naturally at your everyday conversational pace and volume.",
  podcast: "Relaxed, clear tech-podcast delivery with natural emphasis on key terms.",
  energetic: "Upbeat, expressive demo narration with slightly brighter energy.",
  calm: "Unhurried, gentle storytelling tone with soft phrasing.",
};

function slugifyVoiceName(displayName: string): string {
  const ascii = displayName
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 32);
  if (ascii.length >= 2) return ascii;
  return `voice-${Date.now().toString(36).slice(-5)}`;
}

interface VoxCpmWorkbenchProps {
  modelId?: string;
  presets: VoxPreset[];
  savedVoices: SavedVoxVoice[];
  onRefreshVoices: () => Promise<void>;
  onModelActivity: () => void;
}

export function VoxCpmWorkbench({
  modelId,
  presets,
  savedVoices,
  onRefreshVoices,
  onModelActivity,
}: VoxCpmWorkbenchProps) {
  const [subView, setSubView] = useState<VoxSubView>("tts");
  const [error, setError] = useState<string | null>(null);

  // ---- View 1: TTS State ----
  const [selectedVoiceType, setSelectedVoiceType] = useState<"default" | "preset" | "cloned">(
    "default",
  );
  const [selectedPresetId, setSelectedPresetId] = useState("");
  const [selectedClonedName, setSelectedClonedName] = useState("");
  const [toneChipId, setToneChipId] = useState("");
  const [customInstruct, setCustomInstruct] = useState("");
  const [text, setText] = useState(SAMPLE_TEXTS[1].text);

  const [speed, setSpeed] = useState(1.0);
  const [preservePitch, setPreservePitch] = useState(true);
  const [pitchSemitones, setPitchSemitones] = useState(0);

  // Advanced VoxCPM2 parameters
  const [steps, setSteps] = useState(15);
  const [cfg, setCfg] = useState(2.0);
  const [temperature, setTemperature] = useState(1.0);
  const [streamChunkPatches, setStreamChunkPatches] = useState(2);
  const [seedInput, setSeedInput] = useState("");
  const [chunkMaxUnits, setChunkMaxUnits] = useState(180);
  const [maxTokens, setMaxTokens] = useState(2000);
  const [trimSilenceVad, setTrimSilenceVad] = useState(true);
  const [autoChunk, setAutoChunk] = useState(true);
  const [useCfgZeroStar, setUseCfgZeroStar] = useState(true);
  const [chunkPreview, setChunkPreview] = useState<string[]>([]);

  const [busy, setBusy] = useState(false);
  const [streamingMode, setStreamingMode] = useState(false);
  const [statusNote, setStatusNote] = useState("");
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [lastAudioBlob, setLastAudioBlob] = useState<Blob | null>(null);
  const [telemetry, setTelemetry] = useState<{
    ttfaMs?: string;
    rtf?: string;
    durationSecs?: string;
    peakMb?: string;
  } | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [copiedCli, setCopiedCli] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const streamPlayerRef = useRef<StreamingPcmPlayer | null>(null);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);

  // ---- View 2: Clone Wizard State ----
  const [cloneAudioBlob, setCloneAudioBlob] = useState<Blob | null>(null);
  const [cloneAudioUrl, setCloneAudioUrl] = useState<string | null>(null);
  const [cloneAudioBase64, setCloneAudioBase64] = useState<string | null>(null);
  const [cloneDurationSecs, setCloneDurationSecs] = useState<number>(0);
  const [cloneMode, setCloneMode] = useState<"fast" | "high_fidelity">("fast");
  const [clonePromptText, setClonePromptText] = useState("");
  const [cloneDisplayName, setCloneDisplayName] = useState("");
  const [cloneSaving, setCloneSaving] = useState(false);
  const cloneFileRef = useRef<HTMLInputElement | null>(null);

  // ---- View 3: LoRA Recording Studio State ----
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [activeDatasetName, setActiveDatasetName] = useState<string>("");
  const [activeDataset, setActiveDataset] = useState<DatasetRecord | null>(null);
  const [newDatasetOpen, setNewDatasetOpen] = useState(false);
  const [newDatasetName, setNewDatasetName] = useState("");
  const [newDatasetSeed, setNewDatasetSeed] = useState(true);
  const [styleFilter, setStyleFilter] = useState("all");
  const [statusFilter, setStatusFilter] = useState<"all" | "unrecorded" | "recorded" | "check">(
    "all",
  );
  const [selectedClipId, setSelectedClipId] = useState<string | null>(null);
  const [bulkText, setBulkText] = useState("");
  const [bulkStyle, setBulkStyle] = useState("natural");
  const [autoReplay, setAutoReplay] = useState(true);
  const [autoNext, setAutoNext] = useState(false);
  const [recToggleSignal, setRecToggleSignal] = useState(0);
  const [exportSummary, setExportSummary] = useState<DatasetExportSummary | null>(null);
  const [clipAudioCacheBust, setClipAudioCacheBust] = useState(0);
  const boothAudioRef = useRef<HTMLAudioElement | null>(null);

  const refreshHistory = useCallback(async () => {
    const items = await fetchHistory("tts", 30);
    setHistory(
      items.filter((i) => {
        const eng = (i.metadata as Record<string, unknown> | undefined)?.engine;
        return !eng || eng === "voxcpm2";
      }),
    );
  }, []);

  const refreshDatasets = useCallback(async () => {
    try {
      const resp = await fetch("/v1/audio/datasets");
      if (!resp.ok) return;
      const data = (await resp.json()) as { datasets?: DatasetSummary[] };
      const list = data.datasets ?? [];
      setDatasets(list);
      setActiveDatasetName((cur) => {
        if (cur && list.some((d) => d.name === cur)) return cur;
        return list[0]?.name ?? "";
      });
    } catch {
      // ignore
    }
  }, []);

  const loadDatasetDetail = useCallback(async (name: string) => {
    if (!name) {
      setActiveDataset(null);
      return;
    }
    try {
      const resp = await fetch(`/v1/audio/datasets/${encodeURIComponent(name)}`);
      if (!resp.ok) return;
      const rec = (await resp.json()) as DatasetRecord;
      setActiveDataset(rec);
      setSelectedClipId((cur) =>
        cur && rec.clips.some((c) => c.id === cur) ? cur : rec.clips[0]?.id ?? null,
      );
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    void refreshHistory();
    void refreshDatasets();
    return () => {
      abortRef.current?.abort();
      streamPlayerRef.current?.dispose();
    };
  }, [refreshHistory, refreshDatasets]);

  useEffect(() => {
    if (activeDatasetName) {
      void loadDatasetDetail(activeDatasetName);
    }
  }, [activeDatasetName, loadDatasetDetail]);

  const activeToneInstruct = useMemo(() => {
    if (toneChipId === "__custom__") return customInstruct.trim();
    return TONE_CHIPS.find((c) => c.id === toneChipId)?.instruct ?? "";
  }, [toneChipId, customInstruct]);

  const effectiveInstruct = useMemo(() => {
    if (selectedVoiceType === "preset" && selectedPresetId) {
      const base = presets.find((p) => p.id === selectedPresetId)?.instruct ?? "";
      if (base && activeToneInstruct && base !== activeToneInstruct) {
        return `${base}, ${activeToneInstruct}`;
      }
      return activeToneInstruct || base;
    }
    return activeToneInstruct;
  }, [selectedVoiceType, selectedPresetId, presets, activeToneInstruct]);

  const buildPayload = useCallback(
    (stream: boolean) => {
      const parsedSeed = seedInput.trim() ? Number(seedInput.trim()) : undefined;
      return {
        model: modelId,
        input: text.trim(),
        voice: selectedVoiceType === "cloned" ? selectedClonedName : undefined,
        preset: selectedVoiceType === "preset" ? selectedPresetId : undefined,
        instruct: activeToneInstruct || undefined,
        speed,
        preservePitch,
        pitchSemitones,
        inferenceTimesteps: steps,
        cfgValue: cfg,
        temperature,
        streamChunkPatches,
        seed:
          parsedSeed !== undefined && Number.isFinite(parsedSeed)
            ? Math.max(0, Math.floor(parsedSeed))
            : undefined,
        chunkMaxUnits,
        maxTokens,
        trimSilenceVad,
        autoChunk,
        useCfgZeroStar,
        stream,
        responseFormat: "wav",
      };
    },
    [
      modelId,
      text,
      selectedVoiceType,
      selectedClonedName,
      selectedPresetId,
      activeToneInstruct,
      speed,
      preservePitch,
      pitchSemitones,
      steps,
      cfg,
      temperature,
      streamChunkPatches,
      seedInput,
      chunkMaxUnits,
      maxTokens,
      trimSilenceVad,
      autoChunk,
      useCfgZeroStar,
    ],
  );

  const handleStop = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    streamPlayerRef.current?.stopPlayback();
    setBusy(false);
    setStreamingMode(false);
    setStatusNote("Stopped");
  };

  const handleSynthesize = useCallback(
    async (stream: boolean) => {
      if (!text.trim() || busy) return;
      setError(null);
      setBusy(true);
      setStreamingMode(stream);
      setTelemetry(null);
      setStatusNote(stream ? "Streaming 48 kHz PCM…" : "Synthesizing WAV…");

      const controller = new AbortController();
      abortRef.current = controller;
      const t0 = performance.now();

      try {
        const resp = await fetch("/v1/audio/speech", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: controller.signal,
          body: JSON.stringify(buildPayload(stream)),
        });
        if (!resp.ok) {
          const body = (await resp.json().catch(() => ({}))) as { error?: string };
          throw new Error(body.error ?? `HTTP ${resp.status}`);
        }
        onModelActivity();

        if (stream && resp.body) {
          const sr = Number(resp.headers.get("x-audio-sample-rate") || "48000");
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
                setStatusNote(`Playing live · TTFA ${firstChunkMs.toFixed(0)}ms`);
              }
              totalBytes += value.byteLength;
              player.pushPcm16(value, sr);
            }
          }

          const wavBlob = player.finishToWav();
          const durationS = totalBytes / (2 * sr);
          const totalMs = performance.now() - t0;
          const rtf = durationS > 0 ? totalMs / 1000 / durationS : 0;

          if (audioUrl && audioUrl.startsWith("blob:")) URL.revokeObjectURL(audioUrl);
          const url = URL.createObjectURL(wavBlob);
          setAudioUrl(url);
          setLastAudioBlob(wavBlob);
          setTelemetry({
            ttfaMs: firstChunkMs !== null ? `${firstChunkMs.toFixed(0)}ms` : undefined,
            rtf: `${rtf.toFixed(2)}×`,
            durationSecs: `${durationS.toFixed(2)}s`,
          });
          setStatusNote(`Stream complete · ${durationS.toFixed(2)}s`);
        } else {
          const blob = await resp.blob();
          if (audioUrl && audioUrl.startsWith("blob:")) URL.revokeObjectURL(audioUrl);
          const url = URL.createObjectURL(blob);
          setAudioUrl(url);
          setLastAudioBlob(blob);
          setTelemetry({
            ttfaMs: resp.headers.get("x-voxcpm-ttfa-ms")
              ? `${resp.headers.get("x-voxcpm-ttfa-ms")}ms`
              : undefined,
            rtf: resp.headers.get("x-voxcpm-rtf")
              ? `${resp.headers.get("x-voxcpm-rtf")}×`
              : undefined,
            durationSecs: resp.headers.get("x-voxcpm-duration-secs")
              ? `${resp.headers.get("x-voxcpm-duration-secs")}s`
              : undefined,
            peakMb: resp.headers.get("x-voxcpm-peak-memory-mb")
              ? `${(Number(resp.headers.get("x-voxcpm-peak-memory-mb")) / 1024).toFixed(2)} GB`
              : undefined,
          });
          setStatusNote("WAV ready");
          void refreshHistory();
        }
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setError(err instanceof Error ? err.message : String(err));
          setStatusNote("Failed");
        }
      } finally {
        abortRef.current = null;
        setBusy(false);
        setStreamingMode(false);
      }
    },
    [text, busy, buildPayload, onModelActivity, audioUrl, refreshHistory],
  );

  const handlePreviewChunks = async () => {
    try {
      const resp = await fetch("/v1/audio/chunk-preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text.trim(), chunkMaxUnits }),
      });
      if (!resp.ok) return;
      const data = (await resp.json()) as { chunks?: string[] };
      setChunkPreview(data.chunks ?? []);
    } catch {
      // ignore
    }
  };

  const previewSavedVoice = (name: string) => {
    const url = `/v1/audio/voices/${encodeURIComponent(name)}/audio/ref`;
    if (previewAudioRef.current) {
      previewAudioRef.current.src = url;
      void previewAudioRef.current.play().catch(() => {});
    }
  };

  const handleDeleteSavedVoice = async (name: string) => {
    await fetch(`/v1/audio/voices/${encodeURIComponent(name)}`, { method: "DELETE" });
    if (selectedClonedName === name) {
      setSelectedClonedName("");
      setSelectedVoiceType("default");
    }
    await onRefreshVoices();
  };

  const sendBlobToClone = async (blob: Blob) => {
    const b64 = await blobToBase64(blob);
    if (cloneAudioUrl && cloneAudioUrl.startsWith("blob:")) URL.revokeObjectURL(cloneAudioUrl);
    setCloneAudioBlob(blob);
    setCloneAudioUrl(URL.createObjectURL(blob));
    setCloneAudioBase64(b64);
    setCloneDurationSecs(0);
    setSubView("clone");
  };

  const handleCloneUpload = async (file: File) => {
    setError(null);
    try {
      const decoded = await decodeAudioFileToWav(file);
      if (cloneAudioUrl && cloneAudioUrl.startsWith("blob:")) URL.revokeObjectURL(cloneAudioUrl);
      setCloneAudioBlob(decoded.wavBlob);
      setCloneAudioUrl(URL.createObjectURL(decoded.wavBlob));
      setCloneAudioBase64(decoded.base64);
      setCloneDurationSecs(decoded.durationSecs);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to decode audio file");
    }
  };

  const handleCloneMicRecorded = (res: RecordedAudioResult) => {
    if (cloneAudioUrl && cloneAudioUrl.startsWith("blob:")) URL.revokeObjectURL(cloneAudioUrl);
    setCloneAudioBlob(res.wavBlob);
    setCloneAudioUrl(URL.createObjectURL(res.wavBlob));
    setCloneAudioBase64(res.base64);
    setCloneDurationSecs(res.durationSecs);
  };

  const handleSaveClonedVoice = async () => {
    if (!cloneAudioBase64 || !cloneDisplayName.trim() || cloneSaving) return;
    if (cloneMode === "high_fidelity" && !clonePromptText.trim()) {
      setError("High-fidelity transcript cloning requires the verbatim transcript.");
      return;
    }
    setCloneSaving(true);
    setError(null);
    try {
      const slug = slugifyVoiceName(cloneDisplayName.trim());
      const resp = await fetch("/v1/audio/voices", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: slug,
          description: cloneDisplayName.trim(),
          refAudioBase64: cloneAudioBase64,
          promptAudioBase64: cloneMode === "high_fidelity" ? cloneAudioBase64 : undefined,
          promptText: cloneMode === "high_fidelity" ? clonePromptText.trim() : undefined,
          trimSilenceVad: true,
        }),
      });
      if (!resp.ok) {
        const body = (await resp.json().catch(() => ({}))) as { error?: string };
        throw new Error(body.error ?? `HTTP ${resp.status}`);
      }
      await onRefreshVoices();
      setSelectedVoiceType("cloned");
      setSelectedClonedName(slug);
      setCloneDisplayName("");
      setSubView("tts");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCloneSaving(false);
    }
  };

  // ---- LoRA Recording Studio Handlers ----
  const handleCreateDataset = async () => {
    const trimmed = newDatasetName.trim();
    if (!trimmed) return;
    setError(null);
    try {
      const slug = slugifyVoiceName(trimmed);
      const resp = await fetch("/v1/audio/datasets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: slug,
          description: trimmed,
          seedDefaultPrompts: newDatasetSeed,
        }),
      });
      if (!resp.ok) {
        const body = (await resp.json().catch(() => ({}))) as { error?: string };
        throw new Error(body.error ?? `HTTP ${resp.status}`);
      }
      setNewDatasetOpen(false);
      setNewDatasetName("");
      await refreshDatasets();
      setActiveDatasetName(slug);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDeleteDataset = async () => {
    if (!activeDatasetName) return;
    await fetch(`/v1/audio/datasets/${encodeURIComponent(activeDatasetName)}`, {
      method: "DELETE",
    });
    setActiveDataset(null);
    setExportSummary(null);
    await refreshDatasets();
  };

  const handleAddClips = async () => {
    if (!activeDatasetName || !bulkText.trim()) return;
    setError(null);
    const resp = await fetch(`/v1/audio/datasets/${encodeURIComponent(activeDatasetName)}/clips`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ style: bulkStyle, text: bulkText.trim(), autoSplit: true }),
    });
    if (!resp.ok) {
      const body = (await resp.json().catch(() => ({}))) as { error?: string };
      setError(body.error ?? `HTTP ${resp.status}`);
      return;
    }
    setBulkText("");
    await loadDatasetDetail(activeDatasetName);
    await refreshDatasets();
  };

  const filteredClips = useMemo(() => {
    if (!activeDataset) return [];
    return activeDataset.clips.filter((c) => {
      if (styleFilter !== "all" && c.style !== styleFilter) return false;
      if (statusFilter === "recorded" && !c.recorded) return false;
      if (statusFilter === "unrecorded" && c.recorded) return false;
      if (statusFilter === "check" && (!c.recorded || c.metrics?.quality === "good")) {
        return false;
      }
      return true;
    });
  }, [activeDataset, styleFilter, statusFilter]);

  const activeClip = useMemo(
    () =>
      activeDataset?.clips.find((c) => c.id === selectedClipId) ?? filteredClips[0] ?? null,
    [activeDataset, selectedClipId, filteredClips],
  );

  const navigateClip = useCallback(
    (delta: number) => {
      if (!activeDataset || activeDataset.clips.length === 0) return;
      const list = filteredClips.length > 0 ? filteredClips : activeDataset.clips;
      const idx = list.findIndex((c) => c.id === activeClip?.id);
      const next = list[(idx + delta + list.length) % list.length];
      if (next) setSelectedClipId(next.id);
    },
    [activeDataset, filteredClips, activeClip],
  );

  const jumpNextUnrecorded = useCallback(() => {
    if (!activeDataset) return;
    const next = activeDataset.clips.find((c) => !c.recorded && c.id !== activeClip?.id);
    if (next) setSelectedClipId(next.id);
  }, [activeDataset, activeClip]);

  const handleSaveClipAudio = useCallback(
    async (res: RecordedAudioResult) => {
      if (!activeDatasetName || !activeClip) return;
      setError(null);
      const resp = await fetch(
        `/v1/audio/datasets/${encodeURIComponent(activeDatasetName)}/clips/${encodeURIComponent(activeClip.id)}/audio`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ audioWavBase64: res.base64 }),
        },
      );
      if (!resp.ok) {
        const body = (await resp.json().catch(() => ({}))) as { error?: string };
        setError(body.error ?? `HTTP ${resp.status}`);
        return;
      }
      setClipAudioCacheBust((n) => n + 1);
      await loadDatasetDetail(activeDatasetName);
      await refreshDatasets();
      if (autoReplay && boothAudioRef.current) {
        setTimeout(() => {
          void boothAudioRef.current?.play().catch(() => {});
        }, 120);
      }
      if (autoNext) {
        setTimeout(() => jumpNextUnrecorded(), autoReplay ? 900 : 150);
      }
    },
    [
      activeDatasetName,
      activeClip,
      loadDatasetDetail,
      refreshDatasets,
      autoReplay,
      autoNext,
      jumpNextUnrecorded,
    ],
  );

  const handleClearClipAudio = async () => {
    if (!activeDatasetName || !activeClip) return;
    await fetch(
      `/v1/audio/datasets/${encodeURIComponent(activeDatasetName)}/clips/${encodeURIComponent(activeClip.id)}/audio`,
      { method: "DELETE" },
    );
    await loadDatasetDetail(activeDatasetName);
    await refreshDatasets();
  };

  const handleDeleteClip = async (clipId: string) => {
    if (!activeDatasetName) return;
    await fetch(
      `/v1/audio/datasets/${encodeURIComponent(activeDatasetName)}/clips/${encodeURIComponent(clipId)}`,
      { method: "DELETE" },
    );
    await loadDatasetDetail(activeDatasetName);
    await refreshDatasets();
  };

  const handleExportDataset = async () => {
    if (!activeDatasetName) return;
    setError(null);
    const resp = await fetch(
      `/v1/audio/datasets/${encodeURIComponent(activeDatasetName)}/export`,
      { method: "POST" },
    );
    if (!resp.ok) {
      const body = (await resp.json().catch(() => ({}))) as { error?: string };
      setError(body.error ?? `HTTP ${resp.status}`);
      return;
    }
    const summary = (await resp.json()) as DatasetExportSummary;
    setExportSummary(summary);
  };

  // Recording Studio keyboard shortcuts (Space, Left/Right, R).
  useEffect(() => {
    if (subView !== "studio") return;
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT")
      ) {
        return;
      }
      if (e.code === "Space") {
        e.preventDefault();
        setRecToggleSignal((n) => n + 1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        navigateClip(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        navigateClip(1);
      } else if (e.key.toLowerCase() === "r") {
        e.preventDefault();
        if (boothAudioRef.current) {
          boothAudioRef.current.currentTime = 0;
          void boothAudioRef.current.play().catch(() => {});
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [subView, navigateClip]);

  const cliMirror = useMemo(() => {
    const parts = ["voxcpm speak", JSON.stringify(text.trim().slice(0, 80) || "Hello")];
    if (selectedVoiceType === "cloned" && selectedClonedName) {
      parts.push(`--voice ${selectedClonedName}`);
    } else if (selectedVoiceType === "preset" && selectedPresetId) {
      parts.push(`--preset ${selectedPresetId}`);
    }
    if (effectiveInstruct) parts.push(`--instruct ${JSON.stringify(effectiveInstruct)}`);
    if (speed !== 1.0) parts.push(`--speed ${speed}`);
    if (!preservePitch) parts.push("--no-preserve-pitch");
    if (pitchSemitones !== 0) parts.push(`--pitch ${pitchSemitones}`);
    if (steps !== 10) parts.push(`--steps ${steps}`);
    if (cfg !== 2.0) parts.push(`--cfg ${cfg}`);
    if (seedInput.trim()) parts.push(`--seed ${seedInput.trim()}`);
    return parts.join(" ");
  }, [
    text,
    selectedVoiceType,
    selectedClonedName,
    selectedPresetId,
    effectiveInstruct,
    speed,
    preservePitch,
    pitchSemitones,
    steps,
    cfg,
    seedInput,
  ]);

  const activeDsSummary = datasets.find((d) => d.name === activeDatasetName);

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <audio ref={previewAudioRef} className="hidden" />

      {/* VoxCPM2 Sub-Navigation Strip */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[#E5E2D9] bg-[#F5F3EC]/80 px-5 py-2 dark:border-[#2A2A27] dark:bg-[#161614]">
        <div className="inline-flex rounded-xl border border-[#E5E2D9] bg-white p-0.5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <button
            type="button"
            onClick={() => setSubView("tts")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
              subView === "tts"
                ? "bg-[#D97757] text-white"
                : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
            }`}
          >
            <AudioLines className="h-3.5 w-3.5" />
            Text to Speech
          </button>
          <button
            type="button"
            onClick={() => setSubView("clone")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
              subView === "clone"
                ? "bg-[#D97757] text-white"
                : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
            }`}
          >
            <Wand2 className="h-3.5 w-3.5" />
            Voice Cloning ({savedVoices.length})
          </button>
          <button
            type="button"
            onClick={() => {
              setSubView("studio");
              void refreshDatasets();
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
              subView === "studio"
                ? "bg-[#D97757] text-white"
                : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
            }`}
          >
            <Mic className="h-3.5 w-3.5" />
            LoRA Recording Studio
            {activeDsSummary
              ? ` (${activeDsSummary.recordedClips}/${activeDsSummary.totalClips})`
              : ""}
          </button>
        </div>

        <span className="text-[11px] text-[#8C8A82]">
          Fast live playback · High-fidelity voices
        </span>
      </div>

      {error && (
        <div className="mx-5 mt-3 rounded-xl border border-red-500/30 bg-red-500/10 px-3.5 py-2 text-xs text-red-600 dark:text-red-300">
          {error}
        </div>
      )}

      {/* ==================== VIEW 1: TEXT TO SPEECH ==================== */}
      {subView === "tts" && (
        <div className="grid min-h-0 flex-1 grid-cols-1 overflow-hidden lg:grid-cols-[minmax(380px,460px)_minmax(0,1fr)]">
          {/* Left Voice & Controls Column */}
          <aside className="space-y-4 overflow-y-auto border-b border-[#E5E2D9] bg-[#F5F3EC]/60 p-4 lg:border-r lg:border-b-0 dark:border-[#2A2A27] dark:bg-[#181816]">
            {/* Step 1: Select Voice */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  1. Choose Voice
                </span>
                <button
                  type="button"
                  onClick={() => setSubView("clone")}
                  className="text-[11px] font-medium text-[#D97757] hover:underline"
                >
                  + Clone new voice
                </button>
              </div>

              {/* Saved Cloned Voices */}
              {savedVoices.length > 0 && (
                <div className="space-y-1.5">
                  <div className="text-[10px] font-medium tracking-wider text-[#8C8A82] uppercase">
                    My Cloned Voices
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {savedVoices.map((v) => {
                      const active =
                        selectedVoiceType === "cloned" && selectedClonedName === v.name;
                      return (
                        <div
                          key={v.name}
                          className={`group flex items-center justify-between gap-1 rounded-xl border px-2.5 py-2 text-xs transition ${
                            active
                              ? "border-[#D97757] bg-[#D97757]/12 dark:bg-[#D97757]/20"
                              : "border-[#E5E2D9] bg-white hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                          }`}
                        >
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedVoiceType("cloned");
                              setSelectedClonedName(v.name);
                            }}
                            className="min-w-0 flex-1 text-left"
                          >
                            <div className="flex items-center gap-1 truncate font-semibold text-[#141413] dark:text-[#F4F3EE]">
                              <Star className="h-3 w-3 shrink-0 text-[#D97757]" />
                              <span className="truncate">{v.description || v.name}</span>
                            </div>
                            <div className="mt-0.5 font-mono text-[9px] text-[#8C8A82]">
                              {v.hasPromptAudio ? "Hi-Fi Clone" : "Fast Clone"}
                              {v.durationSecs ? ` · ${v.durationSecs.toFixed(1)}s` : ""}
                            </div>
                          </button>
                          <div className="flex shrink-0 items-center gap-0.5">
                            <button
                              type="button"
                              title="Preview reference audio"
                              onClick={() => previewSavedVoice(v.name)}
                              className="rounded p-1 text-[#6B6A64] hover:bg-black/10 dark:hover:bg-white/10"
                            >
                              <Play className="h-3 w-3" />
                            </button>
                            <button
                              type="button"
                              title="Delete cloned voice"
                              onClick={() => void handleDeleteSavedVoice(v.name)}
                              className="rounded p-1 text-[#8C8A82] opacity-0 transition hover:bg-red-500/15 hover:text-red-500 group-hover:opacity-100"
                            >
                              <Trash2 className="h-3 w-3" />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Built-in Presets */}
              <div className="space-y-1.5">
                <div className="text-[10px] font-medium tracking-wider text-[#8C8A82] uppercase">
                  Built-in Voice Design Presets
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedVoiceType("default");
                      setSelectedPresetId("");
                    }}
                    className={`rounded-xl border px-2.5 py-2 text-left text-xs transition ${
                      selectedVoiceType === "default"
                        ? "border-[#D97757] bg-[#D97757]/12 dark:bg-[#D97757]/20"
                        : "border-[#E5E2D9] bg-white hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                    }`}
                  >
                    <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                      Default Natural
                    </div>
                    <div className="text-[10px] text-[#8C8A82]">Base VoxCPM2 voice</div>
                  </button>

                  {presets.map((p) => {
                    const active =
                      selectedVoiceType === "preset" && selectedPresetId === p.id;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => {
                          setSelectedVoiceType("preset");
                          setSelectedPresetId(p.id);
                        }}
                        className={`rounded-xl border px-2.5 py-2 text-left text-xs transition ${
                          active
                            ? "border-[#D97757] bg-[#D97757]/12 dark:bg-[#D97757]/20"
                            : "border-[#E5E2D9] bg-white hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                        }`}
                      >
                        <div className="truncate font-semibold text-[#141413] dark:text-[#F4F3EE]">
                          {p.label}
                        </div>
                        <div className="truncate text-[10px] text-[#8C8A82]">
                          {p.labelZh || p.category}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Step 2: Speed, Pitch & Tone */}
            <div className="space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-3.5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                2. Speed, Pitch &amp; Tone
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

              {/* 11 Tone Chips */}
              <div className="space-y-1.5">
                <div className="text-xs text-[#57564F] dark:text-[#B5B3AB]">
                  Tone / Speaking Style
                </div>
                <div className="flex flex-wrap gap-1">
                  {TONE_CHIPS.map((c) => (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => setToneChipId(c.id)}
                      className={`rounded-full px-2.5 py-0.5 text-[10px] font-medium transition ${
                        toneChipId === c.id
                          ? "bg-[#D97757] text-white"
                          : "border border-[#E5E2D9] bg-[#FAF9F5] text-[#57564F] hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#B5B3AB]"
                      }`}
                    >
                      {c.label}
                    </button>
                  ))}
                </div>
                {toneChipId === "__custom__" && (
                  <input
                    value={customInstruct}
                    onChange={(e) => setCustomInstruct(e.target.value)}
                    placeholder="Custom voice-design style instruction…"
                    className="mt-1.5 w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  />
                )}
              </div>
            </div>

            {/* Collapsible Advanced Settings */}
            <details className="rounded-2xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <summary className="flex cursor-pointer list-none items-center justify-between text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
                <span>Advanced Settings</span>
                <span className="inline-flex items-center gap-1 text-[11px] text-[#8C8A82]">
                  Optional
                  <ChevronDown className="h-3.5 w-3.5" />
                </span>
              </summary>
              <div className="mt-3 space-y-2.5 border-t border-[#ECE9DF] pt-3 text-xs dark:border-[#2A2A27]">
                <div className="grid grid-cols-2 gap-2.5">
                  <label className="space-y-1">
                    <span className="flex justify-between text-[11px] text-[#6B6A64]">
                      <span>CFM Steps</span>
                      <span className="font-mono">{steps}</span>
                    </span>
                    <input
                      type="range"
                      min={1}
                      max={32}
                      step={1}
                      value={steps}
                      onChange={(e) => setSteps(Number(e.target.value))}
                      className="w-full accent-[#D97757]"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="flex justify-between text-[11px] text-[#6B6A64]">
                      <span>CFG Scale</span>
                      <span className="font-mono">{cfg.toFixed(1)}</span>
                    </span>
                    <input
                      type="range"
                      min={0.5}
                      max={5.0}
                      step={0.1}
                      value={cfg}
                      onChange={(e) => setCfg(Number(e.target.value))}
                      className="w-full accent-[#D97757]"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="flex justify-between text-[11px] text-[#6B6A64]">
                      <span>Temperature</span>
                      <span className="font-mono">{temperature.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={0.1}
                      max={2.0}
                      step={0.05}
                      value={temperature}
                      onChange={(e) => setTemperature(Number(e.target.value))}
                      className="w-full accent-[#D97757]"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="flex justify-between text-[11px] text-[#6B6A64]">
                      <span>Stream Patches</span>
                      <span className="font-mono">{streamChunkPatches}</span>
                    </span>
                    <input
                      type="range"
                      min={1}
                      max={8}
                      step={1}
                      value={streamChunkPatches}
                      onChange={(e) => setStreamChunkPatches(Number(e.target.value))}
                      className="w-full accent-[#D97757]"
                    />
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <div className="space-y-1">
                    <span className="block text-[11px] text-[#6B6A64]">Seed</span>
                    <div className="flex gap-1">
                      <input
                        type="number"
                        placeholder="Random"
                        value={seedInput}
                        onChange={(e) => setSeedInput(e.target.value)}
                        className="min-w-0 flex-1 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-1 font-mono text-xs dark:border-[#2E2E2B] dark:bg-[#141413]"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          setSeedInput(String(Math.floor(Math.random() * 1_000_000)))
                        }
                        className="rounded-lg border border-[#E5E2D9] px-2 text-[#57564F] dark:border-[#2E2E2B]"
                      >
                        <Dices className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                  <label className="space-y-1">
                    <span className="block text-[11px] text-[#6B6A64]">Max Patches</span>
                    <input
                      type="number"
                      min={10}
                      max={8192}
                      value={maxTokens}
                      onChange={(e) => setMaxTokens(Number(e.target.value) || 2000)}
                      className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-1 font-mono text-xs dark:border-[#2E2E2B] dark:bg-[#141413]"
                    />
                  </label>
                </div>

                <div className="flex items-end gap-2">
                  <label className="flex-1 space-y-1">
                    <span className="block text-[11px] text-[#6B6A64]">
                      Chunk Units ({chunkMaxUnits})
                    </span>
                    <input
                      type="range"
                      min={40}
                      max={1000}
                      step={10}
                      value={chunkMaxUnits}
                      onChange={(e) => setChunkMaxUnits(Number(e.target.value))}
                      className="w-full accent-[#D97757]"
                    />
                  </label>
                  <button
                    type="button"
                    onClick={() => void handlePreviewChunks()}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] font-medium hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
                  >
                    <Scissors className="h-3 w-3" />
                    Preview Chunks
                  </button>
                </div>

                <div className="flex flex-wrap gap-3 pt-1 text-[11px] text-[#57564F] dark:text-[#B5B3AB]">
                  <label className="flex cursor-pointer items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={autoChunk}
                      onChange={(e) => setAutoChunk(e.target.checked)}
                      className="accent-[#D97757]"
                    />
                    Auto-chunk
                  </label>
                  <label className="flex cursor-pointer items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={useCfgZeroStar}
                      onChange={(e) => setUseCfgZeroStar(e.target.checked)}
                      className="accent-[#D97757]"
                    />
                    CFG-Zero*
                  </label>
                  <label className="flex cursor-pointer items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={trimSilenceVad}
                      onChange={(e) => setTrimSilenceVad(e.target.checked)}
                      className="accent-[#D97757]"
                    />
                    Trim Ref VAD
                  </label>
                </div>

                {chunkPreview.length > 0 && (
                  <div className="space-y-1 rounded-xl bg-[#FAF9F5] p-2 dark:bg-[#141413]">
                    <div className="text-[10px] font-medium text-[#8C8A82]">
                      Chunk Preview ({chunkPreview.length} segments)
                    </div>
                    {chunkPreview.map((ch, i) => (
                      <div
                        key={i}
                        className="rounded-lg border border-[#E5E2D9] bg-white px-2 py-1 text-[11px] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                      >
                        <span className="mr-1.5 font-mono text-[10px] text-[#D97757]">
                          #{i + 1}
                        </span>
                        {ch}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </details>
          </aside>

          {/* Right Script, Live Streaming Player & History Column */}
          <section className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto p-5">
            <div className="w-full space-y-4">
              {/* Step 3: Text & Actions */}
              <div className="space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                    3. Enter Text &amp; Synthesize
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
                  rows={6}
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  onKeyDown={(e) => {
                    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                      e.preventDefault();
                      void handleSynthesize(true);
                    }
                  }}
                  placeholder="Type text to speak in Chinese, English, or mixed…"
                  className="w-full rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3 text-sm leading-relaxed outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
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
                    Speak Now (Live Stream)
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
                      onClick={handleStop}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-red-600 px-3 py-2 text-xs font-semibold text-white hover:bg-red-500"
                    >
                      <Square className="h-3.5 w-3.5 fill-current" />
                      Stop
                    </button>
                  )}

                  {statusNote && (
                    <span className="ml-auto font-mono text-[11px] text-[#6B6A64] dark:text-[#A3A199]">
                      {statusNote}
                    </span>
                  )}
                </div>
              </div>

              {/* Waveform Player + Telemetry + Clone-From-Output */}
              <div className="space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                    Output Audio
                  </span>
                  {telemetry && (
                    <div className="flex flex-wrap gap-1.5 font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                      {telemetry.ttfaMs && (
                        <span className="rounded bg-[#D97757]/12 px-2 py-0.5 text-[#C66545] dark:text-[#E89174]">
                          TTFA {telemetry.ttfaMs}
                        </span>
                      )}
                      {telemetry.rtf && (
                        <span className="rounded bg-[#F2EFE7] px-2 py-0.5 dark:bg-[#262624]">
                          RTF {telemetry.rtf}
                        </span>
                      )}
                      {telemetry.durationSecs && (
                        <span className="rounded bg-[#F2EFE7] px-2 py-0.5 dark:bg-[#262624]">
                          {telemetry.durationSecs}
                        </span>
                      )}
                      {telemetry.peakMb && (
                        <span className="rounded bg-[#F2EFE7] px-2 py-0.5 dark:bg-[#262624]">
                          Peak {telemetry.peakMb}
                        </span>
                      )}
                    </div>
                  )}
                </div>

                <WaveformPlayer
                  compact
                  src={audioUrl}
                  height={76}
                  extraControls={
                    audioUrl ? (
                      <>
                        {lastAudioBlob && (
                          <button
                            type="button"
                            onClick={() => void sendBlobToClone(lastAudioBlob)}
                            className="inline-flex items-center gap-1 rounded-lg border border-[#D97757]/50 bg-[#D97757]/10 px-2.5 py-1 text-xs font-medium text-[#C66545] hover:bg-[#D97757]/20 dark:text-[#E89174]"
                          >
                            <Wand2 className="h-3.5 w-3.5" />
                            Clone This Voice
                          </button>
                        )}
                        <a
                          href={audioUrl}
                          download="voxcpm2-speech.wav"
                          className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-xs font-medium hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
                        >
                          <Download className="h-3.5 w-3.5" />
                          WAV
                        </a>
                      </>
                    ) : null
                  }
                />

                {/* Equivalent CLI Mirror */}
                <div className="rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] p-2.5 dark:border-[#2A2A27] dark:bg-[#141413]">
                  <div className="mb-1 flex items-center justify-between text-[10px] text-[#8C8A82]">
                    <span>Equivalent CLI</span>
                    <button
                      type="button"
                      onClick={() => {
                        void copyTextToClipboard(cliMirror).then((ok) => {
                          if (ok) {
                            setCopiedCli(true);
                            setTimeout(() => setCopiedCli(false), 1600);
                          }
                        });
                      }}
                      className="inline-flex items-center gap-1 hover:text-[#141413] dark:hover:text-[#F4F3EE]"
                    >
                      {copiedCli ? (
                        <Check className="h-3 w-3 text-emerald-500" />
                      ) : (
                        <Copy className="h-3 w-3" />
                      )}
                      {copiedCli ? "Copied" : "Copy"}
                    </button>
                  </div>
                  <code className="block overflow-x-auto font-mono text-[11px] whitespace-nowrap text-[#57564F] dark:text-[#B5B3AB]">
                    {cliMirror}
                  </code>
                </div>
              </div>

              {/* Recent History */}
              <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-xs font-semibold">Recent History ({history.length})</span>
                  <button
                    type="button"
                    onClick={() => void refreshHistory()}
                    className="rounded p-1 text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                  </button>
                </div>
                {history.length === 0 ? (
                  <p className="text-xs text-[#8C8A82]">No generated clips yet.</p>
                ) : (
                  <div className="space-y-2">
                    {history.slice(0, 15).map((item) => (
                      <div
                        key={item.id}
                        className="group flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] px-3 py-2 text-xs dark:border-[#2A2A27] dark:bg-[#141413]"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="truncate font-medium text-[#141413] dark:text-[#F4F3EE]">
                            {item.title}
                          </div>
                          <div className="font-mono text-[10px] text-[#8C8A82]">
                            {formatBytes(item.sizeBytes)} · {formatTimeAgo(item.createdAtUnixS)}
                          </div>
                        </div>
                        <div className="flex items-center gap-2">
                          <audio controls src={item.url} className="h-8 w-44" />
                          <a
                            href={item.url}
                            download={`voxcpm-${item.id.slice(0, 8)}.wav`}
                            className="rounded-lg border border-[#E5E2D9] p-1.5 text-[#57564F] hover:bg-white dark:border-[#2E2E2B] dark:text-[#B5B3AB]"
                            title="Download WAV"
                          >
                            <Download className="h-3.5 w-3.5" />
                          </a>
                          <button
                            type="button"
                            title="Delete"
                            onClick={() =>
                              void deleteArtifact(item.id).then(() => refreshHistory())
                            }
                            className="rounded p-1 text-[#8C8A82] opacity-0 transition hover:bg-red-500/15 hover:text-red-500 group-hover:opacity-100"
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
      )}

      {/* ==================== VIEW 2: VOICE CLONING WIZARD ==================== */}
      {subView === "clone" && (
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto p-5">
          <div className="grid w-full grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.2fr)_minmax(0,0.8fr)]">
            {/* 3-Step Clone Wizard */}
            <div className="space-y-4 rounded-2xl border border-[#E5E2D9] bg-white p-5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div>
                <h2 className="font-serif-editorial text-lg font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  Clone a Voice in 3 Steps
                </h2>
                <p className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                  Provide 5–15 seconds of clean speech from mic or any audio file (auto-converted to
                  16-bit mono WAV).
                </p>
              </div>

              {/* Step 1: Mic or Upload */}
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                <div className="space-y-2.5 rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3.5 dark:border-[#2E2E2B] dark:bg-[#141413]">
                  <div className="text-xs font-semibold">1A. Record Microphone</div>
                  <p className="rounded-lg bg-white p-2 text-[11px] leading-relaxed text-[#57564F] dark:bg-[#1C1C1A] dark:text-[#A3A199]">
                    Recommended script: “{CLONE_SAMPLE_PROMPT}”
                  </p>
                  <MicRecorder
                    rawFidelity
                    onRecorded={handleCloneMicRecorded}
                    onError={(m) => setError(m)}
                    startLabel="Record Reference"
                    stopLabel="Stop Recording"
                  />
                </div>

                <div
                  onClick={() => cloneFileRef.current?.click()}
                  className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-[#DFDCD2] bg-[#FAF9F5] p-4 text-center transition hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                >
                  <input
                    ref={cloneFileRef}
                    type="file"
                    accept="audio/*,.wav,.mp3,.m4a,.ogg,.flac"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void handleCloneUpload(f);
                    }}
                  />
                  <Upload className="mb-2 h-6 w-6 text-[#D97757]" />
                  <div className="text-xs font-semibold">1B. Upload Audio File</div>
                  <div className="mt-0.5 text-[11px] text-[#8C8A82]">
                    WAV, MP3, M4A, OGG, FLAC (decoded in browser)
                  </div>
                </div>
              </div>

              {cloneAudioUrl && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-3 text-xs">
                  <div className="flex items-center gap-2 font-medium text-emerald-700 dark:text-emerald-300">
                    <Check className="h-4 w-4" />
                    Reference audio ready
                    {cloneDurationSecs > 0 ? ` (${cloneDurationSecs.toFixed(1)}s)` : ""}
                  </div>
                  <div className="flex items-center gap-2">
                    <audio controls src={cloneAudioUrl} className="h-8 w-56" />
                    <button
                      type="button"
                      onClick={() => {
                        setCloneAudioBlob(null);
                        setCloneAudioUrl(null);
                        setCloneAudioBase64(null);
                      }}
                      className="rounded-lg border border-red-500/30 px-2 py-1 text-[11px] text-red-600 dark:text-red-300"
                    >
                      Clear
                    </button>
                  </div>
                </div>
              )}

              {/* Step 2: Clone Mode */}
              <div className="space-y-2">
                <div className="text-xs font-semibold">2. Cloning Mode</div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  <button
                    type="button"
                    onClick={() => setCloneMode("fast")}
                    className={`rounded-xl border p-3 text-left transition ${
                      cloneMode === "fast"
                        ? "border-[#D97757] bg-[#D97757]/12"
                        : "border-[#E5E2D9] dark:border-[#2E2E2B]"
                    }`}
                  >
                    <div className="text-xs font-semibold">Fast Clone (Recommended)</div>
                    <div className="mt-0.5 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                      Timbre reference only — supports style instructions &amp; fast switching.
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={() => setCloneMode("high_fidelity")}
                    className={`rounded-xl border p-3 text-left transition ${
                      cloneMode === "high_fidelity"
                        ? "border-[#D97757] bg-[#D97757]/12"
                        : "border-[#E5E2D9] dark:border-[#2E2E2B]"
                    }`}
                  >
                    <div className="text-xs font-semibold">High-Fidelity Transcript Clone</div>
                    <div className="mt-0.5 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                      Ultimate continuation cloning using reference audio + exact spoken transcript.
                    </div>
                  </button>
                </div>

                {cloneMode === "high_fidelity" && (
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-[#57564F] dark:text-[#B5B3AB]">
                        Exact transcript of reference audio
                      </span>
                      <button
                        type="button"
                        onClick={() => setClonePromptText(CLONE_SAMPLE_PROMPT)}
                        className="text-[11px] text-[#D97757] hover:underline"
                      >
                        Fill recommended script
                      </button>
                    </div>
                    <textarea
                      rows={2}
                      value={clonePromptText}
                      onChange={(e) => setClonePromptText(e.target.value)}
                      placeholder="Enter the exact words spoken in the reference recording…"
                      className="w-full rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-2.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                    />
                  </div>
                )}
              </div>

              {/* Step 3: Name & Save */}
              <div className="flex flex-wrap items-end gap-3 border-t border-[#ECE9DF] pt-4 dark:border-[#2A2A27]">
                <label className="min-w-[200px] flex-1 space-y-1">
                  <span className="block text-xs font-semibold">
                    3. Voice Name (Chinese or English)
                  </span>
                  <input
                    value={cloneDisplayName}
                    onChange={(e) => setCloneDisplayName(e.target.value)}
                    placeholder="e.g. Tyr Podcast Voice / 播客音色"
                    className="w-full rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] px-3 py-2 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  />
                </label>
                <button
                  type="button"
                  disabled={!cloneAudioBlob || !cloneDisplayName.trim() || cloneSaving}
                  onClick={() => void handleSaveClonedVoice()}
                  className="inline-flex items-center gap-2 rounded-xl bg-[#D97757] px-5 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-[#C66545] disabled:opacity-45"
                >
                  {cloneSaving ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Sparkles className="h-4 w-4" />
                  )}
                  Save &amp; Use Voice
                </button>
              </div>
            </div>

            {/* Saved Voice Library */}
            <div className="space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div className="flex items-center justify-between">
                <h3 className="font-serif-editorial text-base font-semibold">
                  My Saved Voices ({savedVoices.length})
                </h3>
                <button
                  type="button"
                  onClick={() => void onRefreshVoices()}
                  className="rounded-lg p-1.5 text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                </button>
              </div>

              {savedVoices.length === 0 ? (
                <div className="rounded-xl border border-dashed border-[#DFDCD2] py-10 text-center text-xs text-[#8C8A82] dark:border-[#2E2E2B]">
                  No cloned voices saved yet. Record or upload a 5–15s sample on the left.
                </div>
              ) : (
                <div className="space-y-2.5">
                  {savedVoices.map((v) => (
                    <div
                      key={v.name}
                      className="rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] p-3 text-xs dark:border-[#2A2A27] dark:bg-[#141413]"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div>
                          <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                            {v.description || v.name}
                          </div>
                          <div className="font-mono text-[10px] text-[#8C8A82]">
                            id: {v.name} · {v.hasPromptAudio ? "Hi-Fi Clone" : "Fast Clone"}
                          </div>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => previewSavedVoice(v.name)}
                            className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-white px-2 py-1 text-[11px] hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                          >
                            <Play className="h-3 w-3" />
                            Preview
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedVoiceType("cloned");
                              setSelectedClonedName(v.name);
                              setSubView("tts");
                            }}
                            className="rounded-lg bg-[#D97757] px-2.5 py-1 text-[11px] font-medium text-white hover:bg-[#C66545]"
                          >
                            Use
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleDeleteSavedVoice(v.name)}
                            className="rounded p-1 text-red-500 hover:bg-red-500/15"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ==================== VIEW 3: LoRA RECORDING STUDIO ==================== */}
      {subView === "studio" && (
        <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
          {/* Top Dataset Toolbar */}
          <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[#E5E2D9] bg-white px-5 py-2.5 text-xs dark:border-[#2A2A27] dark:bg-[#181816]">
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={activeDatasetName}
                onChange={(e) => setActiveDatasetName(e.target.value)}
                className="rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs font-medium dark:border-[#2E2E2B] dark:bg-[#141413]"
              >
                {datasets.length === 0 ? (
                  <option value="">No datasets yet</option>
                ) : (
                  datasets.map((d) => (
                    <option key={d.name} value={d.name}>
                      {d.description || d.name} ({d.recordedClips}/{d.totalClips} ·{" "}
                      {d.totalDurationSecs.toFixed(0)}s)
                    </option>
                  ))
                )}
              </select>

              <button
                type="button"
                onClick={() => setNewDatasetOpen((v) => !v)}
                className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-medium hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
              >
                <Plus className="h-3.5 w-3.5" />
                New Dataset
              </button>

              {activeDatasetName && (
                <button
                  type="button"
                  onClick={() => void handleDeleteDataset()}
                  className="inline-flex items-center gap-1 rounded-lg border border-red-500/30 px-2.5 py-1.5 text-red-600 hover:bg-red-500/10 dark:text-red-400"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Delete
                </button>
              )}
            </div>

            {activeDatasetName && (
              <button
                type="button"
                onClick={() => void handleExportDataset()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#D97757] px-3 py-1.5 font-semibold text-white hover:bg-[#C66545]"
              >
                <FolderOutput className="h-3.5 w-3.5" />
                Export 16 kHz LoRA Dataset
              </button>
            )}
          </div>

          {newDatasetOpen && (
            <div className="flex flex-wrap items-center gap-3 border-b border-[#E5E2D9] bg-[#F5F3EC] px-5 py-3 text-xs dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
              <input
                value={newDatasetName}
                onChange={(e) => setNewDatasetName(e.target.value)}
                placeholder="Dataset name (e.g. my-podcast-voice)…"
                className="w-64 rounded-lg border border-[#E5E2D9] bg-white px-3 py-1.5 outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
              />
              <label className="flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={newDatasetSeed}
                  onChange={(e) => setNewDatasetSeed(e.target.checked)}
                  className="accent-[#D97757]"
                />
                Pre-fill 70 curated bilingual prompts (Natural / Podcast / Energetic / Calm)
              </label>
              <button
                type="button"
                disabled={!newDatasetName.trim()}
                onClick={() => void handleCreateDataset()}
                className="rounded-lg bg-[#D97757] px-3 py-1.5 font-semibold text-white disabled:opacity-45"
              >
                Create
              </button>
            </div>
          )}

          {exportSummary && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-emerald-500/30 bg-emerald-500/10 px-5 py-2 text-xs text-emerald-700 dark:text-emerald-300">
              <span>
                Exported {exportSummary.totalExported} clips ({exportSummary.trainClips} train /{" "}
                {exportSummary.valClips} val · {exportSummary.totalDurationSecs.toFixed(1)}s) to{" "}
                <code className="font-mono">{exportSummary.exportDir}</code>
              </span>
              <button
                type="button"
                onClick={() => void copyTextToClipboard(exportSummary.exportDir)}
                className="rounded border border-emerald-500/40 px-2 py-0.5 text-[11px] hover:bg-emerald-500/15"
              >
                Copy Path
              </button>
            </div>
          )}

          {!activeDataset ? (
            <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
              <Layers className="mb-3 h-10 w-10 text-[#D97757]/60" />
              <h3 className="font-serif-editorial text-xl">VoxCPM2 LoRA Recording Studio</h3>
              <p className="mt-1 max-w-md text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                Create a recording dataset with 70 curated multi-style prompts, record with live VU
                metering &amp; automated audio quality inspection, and export 16 kHz JSONL directly
                for LoRA fine-tuning.
              </p>
              <button
                type="button"
                onClick={() => setNewDatasetOpen(true)}
                className="mt-4 inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-4 py-2 text-xs font-semibold text-white"
              >
                <Plus className="h-4 w-4" />
                Create First Dataset
              </button>
            </div>
          ) : (
            <div className="grid min-h-0 flex-1 grid-cols-1 overflow-hidden lg:grid-cols-[400px_minmax(0,1fr)]">
              {/* Left Clip List & Bulk Add */}
              <aside className="flex min-h-0 flex-col border-b border-[#E5E2D9] bg-[#F5F3EC]/60 lg:border-r lg:border-b-0 dark:border-[#2A2A27] dark:bg-[#181816]">
                <div className="space-y-2 border-b border-[#E5E2D9] p-3 dark:border-[#2A2A27]">
                  <div className="flex flex-wrap gap-1">
                    {["all", "natural", "podcast", "energetic", "calm"].map((st) => (
                      <button
                        key={st}
                        type="button"
                        onClick={() => setStyleFilter(st)}
                        className={`rounded-full px-2 py-0.5 text-[10px] capitalize ${
                          styleFilter === st
                            ? "bg-[#D97757] text-white"
                            : "border border-[#E5E2D9] bg-white text-[#6B6A64] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                        }`}
                      >
                        {st}
                      </button>
                    ))}
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {(
                      [
                        { id: "all", label: "All" },
                        { id: "unrecorded", label: "Unrecorded" },
                        { id: "recorded", label: "Recorded" },
                        { id: "check", label: "Needs Check" },
                      ] as const
                    ).map((sf) => (
                      <button
                        key={sf.id}
                        type="button"
                        onClick={() => setStatusFilter(sf.id)}
                        className={`rounded-md px-2 py-0.5 text-[10px] ${
                          statusFilter === sf.id
                            ? "bg-[#141413] text-white dark:bg-[#F4F3EE] dark:text-[#141413]"
                            : "text-[#6B6A64] hover:bg-black/5 dark:text-[#9E9C94]"
                        }`}
                      >
                        {sf.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="flex-1 space-y-1.5 overflow-y-auto p-3">
                  {filteredClips.map((clip, i) => {
                    const active = activeClip?.id === clip.id;
                    const q = clip.metrics?.quality;
                    return (
                      <div
                        key={clip.id}
                        className={`group flex items-start justify-between gap-2 rounded-xl border px-2.5 py-2 text-xs transition ${
                          active
                            ? "border-[#D97757] bg-[#D97757]/12"
                            : "border-[#E5E2D9] bg-white hover:border-[#D97757]/40 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => setSelectedClipId(clip.id)}
                          className="min-w-0 flex-1 text-left"
                        >
                          <div className="flex items-center gap-1.5 font-mono text-[10px]">
                            <span className="text-[#8C8A82]">#{i + 1}</span>
                            <span className="rounded bg-[#F2EFE7] px-1.5 py-0.5 capitalize dark:bg-[#262624]">
                              {clip.style}
                            </span>
                            {clip.recorded ? (
                              <span
                                className={`rounded px-1.5 py-0.5 ${
                                  q === "good"
                                    ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                    : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                                }`}
                              >
                                {q ?? "recorded"}
                              </span>
                            ) : (
                              <span className="text-[#8C8A82]">pending</span>
                            )}
                          </div>
                          <p className="mt-1 line-clamp-2 text-[11px] text-[#141413] dark:text-[#F4F3EE]">
                            {clip.text}
                          </p>
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleDeleteClip(clip.id)}
                          className="rounded p-1 text-[#8C8A82] opacity-0 hover:bg-red-500/15 hover:text-red-500 group-hover:opacity-100"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    );
                  })}
                </div>

                {/* Add Custom Prompts */}
                <div className="space-y-2 border-t border-[#E5E2D9] p-3 text-xs dark:border-[#2A2A27]">
                  <div className="flex items-center justify-between">
                    <span className="font-medium">Add Custom Script</span>
                    <select
                      value={bulkStyle}
                      onChange={(e) => setBulkStyle(e.target.value)}
                      className="rounded border border-[#E5E2D9] bg-white px-2 py-0.5 text-[10px] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                    >
                      <option value="natural">Natural</option>
                      <option value="podcast">Podcast</option>
                      <option value="energetic">Energetic</option>
                      <option value="calm">Calm</option>
                    </select>
                  </div>
                  <div className="flex gap-1.5">
                    <input
                      value={bulkText}
                      onChange={(e) => setBulkText(e.target.value)}
                      placeholder="Paste lines (auto-splits by punctuation)…"
                      className="min-w-0 flex-1 rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs dark:border-[#2E2E2B] dark:bg-[#141413]"
                    />
                    <button
                      type="button"
                      disabled={!bulkText.trim()}
                      onClick={() => void handleAddClips()}
                      className="rounded-lg bg-[#D97757] px-3 py-1.5 font-medium text-white disabled:opacity-45"
                    >
                      Add
                    </button>
                  </div>
                </div>
              </aside>

              {/* Right Sticky Teleprompter Recording Booth */}
              <section className="flex min-h-0 flex-1 flex-col overflow-y-auto p-6">
                {activeClip ? (
                  <div className="w-full space-y-5">
                    <div className="rounded-2xl border border-[#E5E2D9] bg-white p-6 shadow-xs dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                        <span className="rounded-full bg-[#D97757]/15 px-3 py-0.5 font-mono text-xs font-semibold text-[#C66545] capitalize dark:text-[#E89174]">
                          {activeClip.style}
                        </span>
                        <span className="font-mono text-[11px] text-[#8C8A82]">
                          Shortcuts: Space = Rec/Stop · ←/→ = Prev/Next · R = Replay
                        </span>
                      </div>

                      <p className="font-serif-editorial text-2xl leading-relaxed text-[#141413] dark:text-[#F4F3EE]">
                        {activeClip.text}
                      </p>

                      <p className="mt-3 text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                        Tip: {STYLE_TIPS[activeClip.style] ?? STYLE_TIPS.natural}
                      </p>
                    </div>

                    <div className="space-y-4 rounded-2xl border border-[#E5E2D9] bg-white p-5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                      <MicRecorder
                        rawFidelity
                        toggleSignal={recToggleSignal}
                        onRecorded={(res) => void handleSaveClipAudio(res)}
                        onError={(m) => setError(m)}
                        startLabel="Record Clip (Space)"
                        stopLabel="Stop & Inspect (Space)"
                      />

                      {activeClip.recorded && (
                        <div className="space-y-2.5 rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] p-3.5 text-xs dark:border-[#2A2A27] dark:bg-[#141413]">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span
                              className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
                                activeClip.metrics?.quality === "good"
                                  ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                  : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                              }`}
                            >
                              Quality: {activeClip.metrics?.quality ?? "recorded"}
                            </span>
                            {activeClip.metrics && (
                              <span className="font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                                {activeClip.metrics.durationSecs.toFixed(2)}s ·{" "}
                                {activeClip.metrics.sampleRate} Hz · Peak{" "}
                                {activeClip.metrics.peakDbfs.toFixed(1)} dBFS · RMS{" "}
                                {activeClip.metrics.rmsDbfs.toFixed(1)} dBFS
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-2">
                            <audio
                              ref={boothAudioRef}
                              controls
                              src={`/v1/audio/datasets/${encodeURIComponent(activeDatasetName)}/clips/${encodeURIComponent(activeClip.id)}/audio?v=${clipAudioCacheBust}`}
                              className="h-9 flex-1"
                            />
                            <button
                              type="button"
                              onClick={() => void handleClearClipAudio()}
                              className="rounded-lg border border-red-500/30 px-2.5 py-1.5 text-xs text-red-600 hover:bg-red-500/10 dark:text-red-400"
                            >
                              Clear Take
                            </button>
                          </div>
                        </div>
                      )}

                      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#ECE9DF] pt-3 text-xs dark:border-[#2A2A27]">
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => navigateClip(-1)}
                            className="rounded-lg border border-[#E5E2D9] px-3 py-1.5 hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
                          >
                            ← Prev
                          </button>
                          <button
                            type="button"
                            onClick={jumpNextUnrecorded}
                            className="rounded-lg border border-[#D97757]/50 bg-[#D97757]/10 px-3 py-1.5 font-medium text-[#C66545] hover:bg-[#D97757]/20 dark:text-[#E89174]"
                          >
                            Next Unrecorded
                          </button>
                          <button
                            type="button"
                            onClick={() => navigateClip(1)}
                            className="rounded-lg border border-[#E5E2D9] px-3 py-1.5 hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
                          >
                            Next →
                          </button>
                        </div>

                        <div className="flex items-center gap-4 text-[11px] text-[#57564F] dark:text-[#B5B3AB]">
                          <label className="flex cursor-pointer items-center gap-1.5">
                            <input
                              type="checkbox"
                              checked={autoReplay}
                              onChange={(e) => setAutoReplay(e.target.checked)}
                              className="accent-[#D97757]"
                            />
                            Auto-replay
                          </label>
                          <label className="flex cursor-pointer items-center gap-1.5">
                            <input
                              type="checkbox"
                              checked={autoNext}
                              onChange={(e) => setAutoNext(e.target.checked)}
                              className="accent-[#D97757]"
                            />
                            Auto-advance
                          </label>
                        </div>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="py-12 text-center text-xs text-[#8C8A82]">
                    Select a prompt on the left to start recording.
                  </div>
                )}
              </section>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
