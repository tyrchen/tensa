import {
  BookmarkPlus,
  Check,
  ChevronDown,
  Copy,
  Dices,
  Disc3,
  Download,
  Library,
  Loader2,
  Music,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  Trash2,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { copyTextToClipboard } from "../clipboard";
import { WaveformPlayer } from "../components/studio/WaveformPlayer";
import {
  cancelRuntimeJob,
  deleteArtifact,
  fetchArtifactMeta,
  fetchHistory,
  formatBytes,
  formatTimeAgo,
  isTerminalJobState,
  type HistoryEntry,
  type JobRecord,
  type ModelSnapshot,
  subscribeJobEvents,
  utf8ByteLength,
} from "../runtimeApi";

interface MusicPageProps {
  models: ModelSnapshot[];
  onModelActivity: () => void;
}

interface MusicPreset {
  id: string;
  label: string;
  labelZh?: string;
  category: string;
  categoryZh?: string;
  caption: string;
  defaultDurationSecs: number;
  defaultBpm: number;
  instrumental: boolean;
}

interface SavedSongMeta {
  id: string;
  title: string;
  caption: string;
  lyrics: string;
  bpm?: number | null;
  keyscale?: string | null;
  timesignature?: string | null;
  language?: string | null;
  abc?: string | null;
  preset?: string | null;
  mode: string;
  seed?: number | null;
  durationSecs: number;
  wavBytes: number;
  createdAtUnix: number;
}

interface MusicPlan {
  bpm?: number;
  caption?: string;
  durationSecs?: number;
  keyscale?: string;
  language?: string;
  timesignature?: string;
}

type MusicTab = "studio" | "library";
type ExecMode = "streamed" | "wholeSong" | "staged";

const CATEGORY_CHIPS = [
  { id: "all", label: "All" },
  { id: "motif", label: "Motif BGM" },
  { id: "pop", label: "Pop & Electronic" },
  { id: "acoustic", label: "Acoustic" },
  { id: "ambient", label: "Ambient" },
];

const DURATION_QUICK = [
  { secs: 30, label: "30s" },
  { secs: 60, label: "1m" },
  { secs: 120, label: "2m" },
  { secs: 240, label: "4m" },
  { secs: 600, label: "10m" },
];

const LYRIC_TAGS = ["[Verse]", "[Chorus]", "[Bridge]", "[Outro]"];

function resolveMusicStageStep(stage?: string, phase?: string): 0 | 1 | 2 | 3 | 4 {
  const s = `${stage ?? ""} ${phase ?? ""}`.toLowerCase();
  if (s.includes("completed") || s.includes("done")) return 4;
  if (s.includes("master")) return 3;
  if (s.includes("dit") || s.includes("vae") || s.includes("render") || s.includes("decode")) {
    return 2;
  }
  if (s.includes("lm") || s.includes("token") || s.includes("music")) return 1;
  return 0;
}

export function MusicPage({ models, onModelActivity }: MusicPageProps) {
  const musicModels = useMemo(
    () => models.filter((m) => m.descriptor.capabilities.includes("music")),
    [models],
  );
  const [selectedModelId, setSelectedModelId] = useState("");
  const activeModel = useMemo(() => {
    if (selectedModelId) {
      const found = musicModels.find((m) => m.descriptor.id === selectedModelId);
      if (found) return found;
    }
    return musicModels.find((m) => m.state === "ready") ?? musicModels[0] ?? null;
  }, [musicModels, selectedModelId]);
  const activeModelId = activeModel?.descriptor.id ?? selectedModelId;
  const isGroovaModel =
    activeModel?.descriptor.family === "groova-music" ||
    activeModelId.toLowerCase().includes("groova");

  const [subTab, setSubTab] = useState<MusicTab>("studio");
  const [presets, setPresets] = useState<MusicPreset[]>([]);
  const [categoryFilter, setCategoryFilter] = useState("all");
  const [selectedPreset, setSelectedPreset] = useState("");

  const [prompt, setPrompt] = useState(
    "Warm cinematic synthwave and soft acoustic guitar pulse for a late-night coding session, atmospheric pads, crisp electronic drums",
  );
  const [withLyrics, setWithLyrics] = useState(false);
  const [lyrics, setLyrics] = useState("");
  const [durationSecs, setDurationSecs] = useState(30);
  const [bpmInput, setBpmInput] = useState("");
  const [mode, setMode] = useState<ExecMode>("streamed");
  const [seedInput, setSeedInput] = useState("");
  const [useAbc, setUseAbc] = useState(false);
  const [inferenceTimesteps, setInferenceTimesteps] = useState(20);
  const [cfgValue, setCfgValue] = useState(1.5);
  const [odeSolver, setOdeSolver] = useState<"euler" | "ab2">("euler");
  const [cfgEndRatio, setCfgEndRatio] = useState(1.0);
  const [ditCacheStride, setDitCacheStride] = useState(2);

  const maxDurationSecs = isGroovaModel ? 400 : 600;
  useEffect(() => {
    if (durationSecs > maxDurationSecs) {
      setDurationSecs(maxDurationSecs);
    }
  }, [durationSecs, maxDurationSecs]);

  const [job, setJob] = useState<JobRecord | null>(null);
  const [startedAtMs, setStartedAtMs] = useState<number | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const [activeArtifact, setActiveArtifact] = useState<HistoryEntry | null>(null);
  const [saveTitle, setSaveTitle] = useState("Untitled Track");
  const [savingLibrary, setSavingLibrary] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [copiedCli, setCopiedCli] = useState(false);

  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [library, setLibrary] = useState<SavedSongMeta[]>([]);
  const [libraryQuery, setLibraryQuery] = useState("");

  const unsubRef = useRef<(() => void) | null>(null);

  const refreshHistory = useCallback(async () => {
    const items = await fetchHistory("music", 30);
    setHistory(items);
    setActiveArtifact((cur) => cur ?? items[0] ?? null);
  }, []);

  const refreshLibrary = useCallback(async () => {
    try {
      const resp = await fetch("/v1/music/library");
      if (!resp.ok) return;
      const data = (await resp.json()) as { songs?: SavedSongMeta[] };
      setLibrary(data.songs ?? []);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    void fetch("/v1/music/presets")
      .then((r) => (r.ok ? r.json() : { presets: [] }))
      .then((data: { presets?: MusicPreset[] }) => {
        setPresets(data.presets ?? []);
      })
      .catch(() => {});
    void refreshHistory();
    void refreshLibrary();
    return () => {
      unsubRef.current?.();
    };
  }, [refreshHistory, refreshLibrary]);

  const isRunning =
    job !== null &&
    (job.state === "queued" || job.state === "loading_model" || job.state === "running");

  // 250ms elapsed timer while generating.
  useEffect(() => {
    if (!isRunning || startedAtMs === null) return;
    const id = window.setInterval(() => {
      setElapsedSec((Date.now() - startedAtMs) / 1000);
    }, 250);
    return () => window.clearInterval(id);
  }, [isRunning, startedAtMs]);

  const applyPreset = (p: MusicPreset) => {
    setSelectedPreset(p.id);
    setPrompt(p.caption);
    setDurationSecs(Math.max(15, Math.min(600, p.defaultDurationSecs)));
    setWithLyrics(!p.instrumental);
    setBpmInput(""); // Keep BPM automatic unless user explicitly overrides.
    setSaveTitle(p.label);
  };

  const handleGenerate = useCallback(async () => {
    if (isRunning || (!prompt.trim() && !selectedPreset)) return;
    setError(null);
    setSavedNotice(null);
    unsubRef.current?.();

    const parsedBpm = bpmInput.trim() ? Number(bpmInput.trim()) : undefined;
    const parsedSeed = seedInput.trim() ? Number(seedInput.trim()) : undefined;
    const clampedDuration = Math.max(15, Math.min(maxDurationSecs, durationSecs));
    const clampedSteps = Math.max(1, Math.min(200, Math.round(inferenceTimesteps)));
    const clampedCfg = Math.max(0, Math.min(10, Number.isFinite(cfgValue) ? cfgValue : 1.5));

    try {
      const payload: Record<string, unknown> = {
        model: activeModelId || undefined,
        prompt: prompt.trim() || undefined,
        preset: selectedPreset || undefined,
        lyrics: withLyrics && lyrics.trim() ? lyrics.trim() : "[Instrumental]",
        durationSecs: clampedDuration,
        seed:
          parsedSeed !== undefined && Number.isFinite(parsedSeed)
            ? Math.max(0, Math.floor(parsedSeed))
            : undefined,
        useAbc,
      };
      if (isGroovaModel) {
        payload.inferenceTimesteps = clampedSteps;
        payload.cfgValue = clampedCfg;
        payload.odeSolver = odeSolver;
        payload.cfgEndRatio = cfgEndRatio;
        payload.ditCacheStride = ditCacheStride;
      } else {
        payload.bpm =
          parsedBpm !== undefined && Number.isFinite(parsedBpm)
            ? Math.max(20, Math.min(300, Math.round(parsedBpm)))
            : undefined;
        payload.mode = mode;
      }

      const resp = await fetch("/v1/music/generations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        const body = (await resp.json().catch(() => ({}))) as { error?: string };
        throw new Error(body.error ?? `HTTP ${resp.status}`);
      }
      const created = (await resp.json()) as JobRecord;
      setJob(created);
      setStartedAtMs(Date.now());
      setElapsedSec(0);
      onModelActivity();

      unsubRef.current = subscribeJobEvents(
        created.id,
        (updated) => {
          setJob(updated);
          if (isTerminalJobState(updated.state)) {
            onModelActivity();
            if (updated.state === "completed" && updated.artifactId) {
              void fetchArtifactMeta(updated.artifactId).then((entry) => {
                if (entry) {
                  setActiveArtifact(entry);
                  setSaveTitle(entry.title.slice(0, 48) || "Untitled Track");
                }
                void refreshHistory();
              });
            } else if (updated.state === "failed") {
              setError(updated.error ?? "Music generation failed");
            }
          }
        },
        (errMsg) => setError(errMsg),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [
    isRunning,
    activeModelId,
    isGroovaModel,
    maxDurationSecs,
    prompt,
    selectedPreset,
    withLyrics,
    lyrics,
    durationSecs,
    bpmInput,
    seedInput,
    mode,
    useAbc,
    inferenceTimesteps,
    cfgValue,
    odeSolver,
    cfgEndRatio,
    ditCacheStride,
    onModelActivity,
    refreshHistory,
  ]);

  const handleCancel = async () => {
    if (!job) return;
    await cancelRuntimeJob(job.id);
    unsubRef.current?.();
    onModelActivity();
  };

  const handleSaveToLibrary = async () => {
    if (!activeArtifact || !saveTitle.trim() || savingLibrary) return;
    setSavingLibrary(true);
    setError(null);
    setSavedNotice(null);
    try {
      const resp = await fetch("/v1/music/library", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          artifactId: activeArtifact.id,
          title: saveTitle.trim(),
          preset: selectedPreset || undefined,
        }),
      });
      if (!resp.ok) {
        const body = (await resp.json().catch(() => ({}))) as { error?: string };
        throw new Error(body.error ?? `HTTP ${resp.status}`);
      }
      setSavedNotice(`Saved "${saveTitle.trim()}" to Library`);
      await refreshLibrary();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingLibrary(false);
    }
  };

  const handleDeleteLibrarySong = async (id: string) => {
    await fetch(`/v1/music/library/${encodeURIComponent(id)}`, { method: "DELETE" });
    await refreshLibrary();
  };

  const handleRemixSong = (song: SavedSongMeta) => {
    setPrompt(song.caption);
    const isInst = !song.lyrics || song.lyrics.trim() === "[Instrumental]";
    setWithLyrics(!isInst);
    setLyrics(isInst ? "" : song.lyrics);
    if (song.durationSecs > 0) {
      setDurationSecs(Math.max(15, Math.min(600, Math.round(song.durationSecs))));
    }
    setBpmInput(song.bpm ? String(song.bpm) : "");
    setSeedInput(song.seed !== undefined && song.seed !== null ? String(song.seed) : "");
    setSelectedPreset(song.preset ?? "");
    if (song.mode === "whole-song" || song.mode === "wholeSong") setMode("wholeSong");
    else if (song.mode === "staged") setMode("staged");
    else setMode("streamed");
    setSaveTitle(`${song.title} (Remix)`);
    setSubTab("studio");
  };

  const handleDeleteHistory = async (id: string) => {
    await deleteArtifact(id);
    if (activeArtifact?.id === id) setActiveArtifact(null);
    await refreshHistory();
  };

  const filteredPresets = useMemo(() => {
    if (categoryFilter === "all") return presets;
    return presets.filter((p) =>
      p.category.toLowerCase().includes(categoryFilter.toLowerCase()),
    );
  }, [presets, categoryFilter]);

  const filteredLibrary = useMemo(() => {
    const q = libraryQuery.trim().toLowerCase();
    if (!q) return library;
    return library.filter(
      (s) =>
        s.title.toLowerCase().includes(q) ||
        s.caption.toLowerCase().includes(q) ||
        (s.preset ?? "").toLowerCase().includes(q),
    );
  }, [library, libraryQuery]);

  const jobMeta = (job?.metadata ?? {}) as Record<string, unknown>;
  const activeArtMeta = (activeArtifact?.metadata ?? {}) as Record<string, unknown>;
  const plan: MusicPlan | null =
    (jobMeta.plan as MusicPlan | undefined) ??
    (activeArtMeta.bpm || activeArtMeta.keyscale
      ? {
          bpm: typeof activeArtMeta.bpm === "number" ? activeArtMeta.bpm : undefined,
          keyscale:
            typeof activeArtMeta.keyscale === "string" ? activeArtMeta.keyscale : undefined,
          timesignature:
            typeof activeArtMeta.timesignature === "string"
              ? activeArtMeta.timesignature
              : undefined,
          language:
            typeof activeArtMeta.language === "string" ? activeArtMeta.language : undefined,
          caption:
            typeof activeArtMeta.refinedCaption === "string"
              ? activeArtMeta.refinedCaption
              : undefined,
        }
      : null);
  const abcScore =
    typeof jobMeta.abc === "string"
      ? jobMeta.abc
      : typeof activeArtMeta.abc === "string"
        ? activeArtMeta.abc
        : null;

  const progressPct = Math.round((job?.progress ?? 0) * 100);
  const activeStep = resolveMusicStageStep(
    typeof jobMeta.stage === "string" ? jobMeta.stage : job?.state,
    typeof jobMeta.phase === "string" ? jobMeta.phase : job?.stage,
  );
  const etaSecs =
    isRunning && job && job.progress > 0.08 && job.progress < 0.99
      ? Math.max(1, Math.round((elapsedSec / job.progress) * (1 - job.progress)))
      : null;

  const promptBytes = utf8ByteLength(prompt);
  const advancedSummary = isGroovaModel
    ? [
        `${inferenceTimesteps} steps`,
        odeSolver === "ab2" ? "AB2" : "Euler",
        cfgEndRatio < 1.0 ? `CFG≤${Math.round(cfgEndRatio * 100)}%` : null,
        ditCacheStride > 1 ? `Cache×${ditCacheStride}` : null,
        `CFG ${cfgValue.toFixed(1)}`,
        seedInput ? `seed ${seedInput}` : null,
        useAbc ? "ABC CoT" : null,
      ]
        .filter(Boolean)
        .join(" · ")
    : [
        bpmInput ? `${bpmInput} BPM` : null,
        mode !== "streamed" ? mode : null,
        seedInput ? `seed ${seedInput}` : null,
        useAbc ? "ABC" : null,
      ]
        .filter(Boolean)
        .join(" · ");

  const cliMirror = useMemo(() => {
    if (isGroovaModel) {
      const body: Record<string, unknown> = {
        model: activeModelId || "groova-music",
        prompt: prompt.trim() || "ambient synth",
        durationSecs,
        inferenceTimesteps,
        cfgValue,
        odeSolver,
        cfgEndRatio,
        ditCacheStride,
      };
      if (withLyrics && lyrics.trim()) body.lyrics = lyrics.trim();
      if (seedInput.trim()) body.seed = Number(seedInput.trim());
      if (useAbc) body.cot = true;
      return `curl -sS -X POST http://127.0.0.1:8080/v1/music/generations -H 'Content-Type: application/json' -d '${JSON.stringify(body)}'`;
    }
    const parts = [
      "acemusic compose",
      `--caption ${JSON.stringify(prompt.trim() || "ambient synth")}`,
      `--duration ${durationSecs}`,
    ];
    if (bpmInput.trim()) parts.push(`--bpm ${bpmInput.trim()}`);
    if (mode !== "streamed") {
      parts.push(`--mode ${mode === "wholeSong" ? "whole-song" : mode}`);
    }
    if (seedInput.trim()) parts.push(`--seed ${seedInput.trim()}`);
    if (useAbc) parts.push("--use-abc");
    if (withLyrics && lyrics.trim()) parts.push(`--lyrics ${JSON.stringify(lyrics.trim())}`);
    return parts.join(" ");
  }, [
    isGroovaModel,
    activeModelId,
    prompt,
    durationSecs,
    inferenceTimesteps,
    cfgValue,
    odeSolver,
    cfgEndRatio,
    ditCacheStride,
    bpmInput,
    mode,
    seedInput,
    useAbc,
    withLyrics,
    lyrics,
  ]);

  const activeJobEngine =
    typeof jobMeta.engine === "string"
      ? jobMeta.engine
      : isGroovaModel
        ? "groova-music"
        : "ace-music";
  const isGroovaJob = activeJobEngine === "groova-music";
  const stagePills = isGroovaJob
    ? [
        { idx: 0, label: "1. Prefill / ABC" },
        { idx: 1, label: "2. FlowHead DiT" },
        { idx: 2, label: "3. MSVAE 48kHz" },
        { idx: 3, label: "4. Stereo WAV" },
      ]
    : [
        { idx: 0, label: "1. Plan" },
        { idx: 1, label: "2. Acoustic Tokens" },
        { idx: 2, label: "3. Audio Render" },
        { idx: 3, label: "4. Master WAV" },
      ];

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 flex-col overflow-hidden bg-[#FAF9F5] dark:bg-[#141413]">
      {/* Sub-header with Studio / Library tabs */}
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-[#E5E2D9] bg-white/80 px-5 dark:border-[#2A2A27] dark:bg-[#181816]/90">
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#D97757]/15 text-[#D97757]">
            <Music className="h-4 w-4" />
          </div>
          <div>
            <h1 className="font-serif-editorial text-base font-semibold leading-tight text-[#141413] dark:text-[#F4F3EE]">
              {isGroovaModel ? "GroovaMusic Studio" : "ACE-Music Studio"}
            </h1>
            <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              {isGroovaModel
                ? "inclusionAI/GroovaMusic · CFM FlowHead DiT · 48 kHz Stereo BigVGAN v2"
                : "ACE-Music-V1-Flash · -16 LUFS · 24-bit · 48 kHz Stereo Mastering"}
            </p>
          </div>
        </div>

        <div className="inline-flex rounded-xl border border-[#E5E2D9] bg-[#F5F3EC] p-0.5 dark:border-[#2E2E2B] dark:bg-[#141413]">
          <button
            type="button"
            onClick={() => setSubTab("studio")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
              subTab === "studio"
                ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                : "text-[#6B6A64] dark:text-[#9E9C94]"
            }`}
          >
            <Disc3 className="h-3.5 w-3.5" />
            Studio
          </button>
          <button
            type="button"
            onClick={() => {
              setSubTab("library");
              void refreshLibrary();
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
              subTab === "library"
                ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                : "text-[#6B6A64] dark:text-[#9E9C94]"
            }`}
          >
            <Library className="h-3.5 w-3.5" />
            Library ({library.length})
          </button>
        </div>
      </div>

      {subTab === "studio" ? (
        <div className="grid min-h-0 flex-1 grid-cols-1 overflow-hidden lg:grid-cols-[minmax(400px,470px)_minmax(0,1fr)]">
          {/* Left Composer Column */}
          <aside className="flex min-h-0 flex-col space-y-4 overflow-y-auto border-b border-[#E5E2D9] bg-[#F5F3EC]/70 p-4 lg:border-r lg:border-b-0 dark:border-[#2A2A27] dark:bg-[#181816]">
            {/* Music Model Selector */}
            <div className="space-y-1">
              <label
                htmlFor="music-model-select"
                className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]"
              >
                Music Model
              </label>
              {musicModels.length > 0 ? (
                <select
                  id="music-model-select"
                  value={activeModelId}
                  onChange={(e) => setSelectedModelId(e.target.value)}
                  className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
                >
                  {musicModels.map((m) => (
                    <option key={m.descriptor.id} value={m.descriptor.id}>
                      {m.descriptor.id} ({m.descriptor.family} · {m.state})
                    </option>
                  ))}
                </select>
              ) : (
                <div className="rounded-lg border border-dashed border-[#DFDCD2] bg-white/60 px-2.5 py-2 text-[11px] text-[#6B6A64] dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#9E9C94]">
                  No music model cached. Run{" "}
                  <code className="font-mono text-[#C66545]">tensa pull groova-music</code> or{" "}
                  <code className="font-mono text-[#C66545]">tensa pull ace-music</code>.
                </div>
              )}
            </div>

            {/* Step 1: Style Presets */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  1. Style Inspiration ({presets.length})
                </span>
                {selectedPreset && (
                  <button
                    type="button"
                    onClick={() => setSelectedPreset("")}
                    className="text-[11px] text-[#D97757] hover:underline"
                  >
                    Clear preset
                  </button>
                )}
              </div>

              <div className="flex flex-wrap gap-1">
                {CATEGORY_CHIPS.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => setCategoryFilter(c.id)}
                    className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium transition ${
                      categoryFilter === c.id
                        ? "bg-[#D97757] text-white"
                        : "border border-[#E5E2D9] bg-white text-[#6B6A64] hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#9E9C94]"
                    }`}
                  >
                    {c.label}
                  </button>
                ))}
              </div>

              <div className="grid max-h-48 grid-cols-2 gap-1.5 overflow-y-auto pr-0.5">
                {filteredPresets.map((p) => {
                  const active = selectedPreset === p.id;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => applyPreset(p)}
                      className={`rounded-xl border p-2 text-left transition ${
                        active
                          ? "border-[#D97757] bg-[#D97757]/12 dark:bg-[#D97757]/20"
                          : "border-[#E5E2D9] bg-white hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                      }`}
                    >
                      <div className="truncate text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                        {p.label}
                      </div>
                      <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[10px] text-[#8C8A82]">
                        <span>{p.defaultDurationSecs}s</span>
                        <span>·</span>
                        <span>{p.instrumental ? "Instrumental" : "Vocal"}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Step 2: Prompt & Lyrics */}
            <div className="space-y-2.5 rounded-2xl border border-[#E5E2D9] bg-white p-3.5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  2. Describe Music
                </span>
                <span
                  className={`font-mono text-[10px] ${
                    promptBytes > 4096 ? "text-red-500" : "text-[#8C8A82]"
                  }`}
                >
                  {promptBytes} / 4096 B
                </span>
              </div>
              <textarea
                rows={4}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                    e.preventDefault();
                    void handleGenerate();
                  }
                }}
                placeholder="Genre, instruments, mood, tempo feel, production aesthetic…"
                className="w-full rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-2.5 text-xs leading-relaxed outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
              />

              {/* Instrumental vs Lyrics Segmented Switch */}
              <div className="grid grid-cols-2 gap-1 rounded-xl border border-[#E5E2D9] bg-[#F5F3EC] p-0.5 dark:border-[#2E2E2B] dark:bg-[#141413]">
                <button
                  type="button"
                  onClick={() => setWithLyrics(false)}
                  className={`rounded-lg py-1 text-xs font-medium transition ${
                    !withLyrics
                      ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                      : "text-[#6B6A64] dark:text-[#9E9C94]"
                  }`}
                >
                  Instrumental
                </button>
                <button
                  type="button"
                  onClick={() => setWithLyrics(true)}
                  className={`rounded-lg py-1 text-xs font-medium transition ${
                    withLyrics
                      ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                      : "text-[#6B6A64] dark:text-[#9E9C94]"
                  }`}
                >
                  With Lyrics
                </button>
              </div>

              {withLyrics && (
                <div className="space-y-1.5">
                  <div className="flex flex-wrap gap-1">
                    {LYRIC_TAGS.map((tag) => (
                      <button
                        key={tag}
                        type="button"
                        onClick={() =>
                          setLyrics((prev) =>
                            prev.trim() ? `${prev.trimEnd()}\n\n${tag}\n` : `${tag}\n`,
                          )
                        }
                        className="rounded-md border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-0.5 font-mono text-[10px] text-[#57564F] hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#B5B3AB]"
                      >
                        + {tag}
                      </button>
                    ))}
                  </div>
                  <textarea
                    rows={4}
                    value={lyrics}
                    onChange={(e) => setLyrics(e.target.value)}
                    placeholder="[Verse]\nNeon lights along the wet street..."
                    className="w-full rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-2.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  />
                </div>
              )}

              {/* Duration Slider + Quick Pills */}
              <div className="space-y-1.5 pt-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    {isGroovaModel ? "Max Duration" : "Duration"}
                  </span>
                  <span className="font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                    {durationSecs}s ({Math.floor(durationSecs / 60)}m {durationSecs % 60}s)
                  </span>
                </div>
                <input
                  type="range"
                  min={15}
                  max={maxDurationSecs}
                  step={5}
                  value={durationSecs}
                  onChange={(e) => setDurationSecs(Number(e.target.value))}
                  className="w-full accent-[#D97757]"
                />
                <div className="flex flex-wrap gap-1">
                  {DURATION_QUICK.filter((d) => d.secs <= maxDurationSecs).map((d) => (
                    <button
                      key={d.secs}
                      type="button"
                      onClick={() => setDurationSecs(d.secs)}
                      className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] transition ${
                        durationSecs === d.secs
                          ? "bg-[#D97757] text-white"
                          : "border border-[#E5E2D9] text-[#6B6A64] hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:text-[#9E9C94]"
                      }`}
                    >
                      {d.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Collapsible Advanced Settings */}
            <details className="rounded-2xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <summary className="flex cursor-pointer list-none items-center justify-between text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
                <span>Advanced Settings</span>
                <span className="inline-flex items-center gap-1 font-mono text-[10px] text-[#8C8A82]">
                  {advancedSummary || "Auto"}
                  <ChevronDown className="h-3.5 w-3.5" />
                </span>
              </summary>
              <div className="mt-3 space-y-3 border-t border-[#ECE9DF] pt-3 dark:border-[#2A2A27]">
                {isGroovaModel ? (
                  <div className="space-y-3">
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-[#6B6A64] dark:text-[#9E9C94]">
                          CFM ODE Steps (FlowHead DiT)
                        </span>
                        <span className="font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                          {inferenceTimesteps}
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {[
                          {
                            label: "Fast AB2 (~1.9× RT)",
                            steps: 14,
                            solver: "ab2" as const,
                            cfgEnd: 0.7,
                            cache: 1,
                          },
                          {
                            label: "Balanced (~1.7× RT)",
                            steps: 20,
                            solver: "euler" as const,
                            cfgEnd: 1.0,
                            cache: 2,
                          },
                          {
                            label: "40 Official",
                            steps: 40,
                            solver: "euler" as const,
                            cfgEnd: 1.0,
                            cache: 1,
                          },
                        ].map((opt) => {
                          const active =
                            inferenceTimesteps === opt.steps &&
                            odeSolver === opt.solver &&
                            Math.abs(cfgEndRatio - opt.cfgEnd) < 0.01 &&
                            ditCacheStride === opt.cache;
                          return (
                            <button
                              key={opt.label}
                              type="button"
                              onClick={() => {
                                setInferenceTimesteps(opt.steps);
                                setOdeSolver(opt.solver);
                                setCfgEndRatio(opt.cfgEnd);
                                setDitCacheStride(opt.cache);
                              }}
                              className={`flex-1 rounded-lg border px-2 py-1 font-mono text-[10px] font-medium transition ${
                                active
                                  ? "border-[#D97757] bg-[#D97757]/12 text-[#C66545] dark:text-[#E89174]"
                                  : "border-[#E5E2D9] bg-[#FAF9F5] text-[#6B6A64] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#9E9C94]"
                              }`}
                            >
                              {opt.label}
                            </button>
                          );
                        })}
                      </div>
                      <input
                        type="number"
                        aria-label="CFM ODE Steps"
                        min={1}
                        max={200}
                        value={inferenceTimesteps}
                        onChange={(e) => setInferenceTimesteps(Number(e.target.value) || 20)}
                        className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                      />
                    </div>

                    <div className="grid grid-cols-2 gap-2">
                      <label className="space-y-1">
                        <span className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                          ODE Solver
                        </span>
                        <select
                          aria-label="ODE Solver"
                          value={odeSolver}
                          onChange={(e) => setOdeSolver(e.target.value as "euler" | "ab2")}
                          className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                        >
                          <option value="euler">Euler (Official)</option>
                          <option value="ab2">AB2 2nd-Order (Fast)</option>
                        </select>
                      </label>
                      <label className="space-y-1">
                        <span className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                          DiT Layer Cache
                        </span>
                        <select
                          aria-label="DiT Layer Cache"
                          value={ditCacheStride}
                          onChange={(e) => setDitCacheStride(Number(e.target.value))}
                          className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                        >
                          <option value={1}>Off (Full DiT)</option>
                          <option value={2}>Stride 2 (+27% faster)</option>
                        </select>
                      </label>
                    </div>

                    <div className="space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-[#6B6A64] dark:text-[#9E9C94]">
                          CFG Interval Cutoff
                        </span>
                        <span className="font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                          {Math.round(cfgEndRatio * 100)}%
                        </span>
                      </div>
                      <input
                        type="range"
                        aria-label="CFG Interval Cutoff"
                        min={0.5}
                        max={1.0}
                        step={0.05}
                        value={cfgEndRatio}
                        onChange={(e) => setCfgEndRatio(Number(e.target.value))}
                        className="w-full accent-[#D97757]"
                      />
                    </div>

                    <div className="space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-[#6B6A64] dark:text-[#9E9C94]">
                          CFG Scale (CFG-Zero* + APG)
                        </span>
                        <span className="font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                          {cfgValue.toFixed(1)}
                        </span>
                      </div>
                      <input
                        type="range"
                        aria-label="CFG Scale"
                        min={0}
                        max={5}
                        step={0.1}
                        value={cfgValue}
                        onChange={(e) => setCfgValue(Number(e.target.value))}
                        className="w-full accent-[#D97757]"
                      />
                    </div>
                  </div>
                ) : (
                  <div className="grid grid-cols-2 gap-2.5">
                    <label className="space-y-1">
                      <span className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                        BPM (blank = Auto)
                      </span>
                      <input
                        type="number"
                        min={20}
                        max={300}
                        placeholder="Auto"
                        value={bpmInput}
                        onChange={(e) => setBpmInput(e.target.value)}
                        className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                        Schedule Mode
                      </span>
                      <select
                        value={mode}
                        onChange={(e) => setMode(e.target.value as ExecMode)}
                        className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                      >
                        <option value="streamed">Streamed (Recommended)</option>
                        <option value="wholeSong">Whole-Song (Global Coherence)</option>
                        <option value="staged">Staged (Low Memory)</option>
                      </select>
                    </label>
                  </div>
                )}

                <div className="flex items-end gap-2">
                  <label className="flex-1 space-y-1">
                    <span className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                      Seed (optional)
                    </span>
                    <input
                      type="number"
                      placeholder="Random"
                      value={seedInput}
                      onChange={(e) => setSeedInput(e.target.value)}
                      className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                    />
                  </label>
                  <button
                    type="button"
                    title="Randomize seed"
                    onClick={() => setSeedInput(String(Math.floor(Math.random() * 1_000_000)))}
                    className="inline-flex h-8 items-center justify-center rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 text-[#57564F] hover:bg-[#F2EFE7] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#B5B3AB]"
                  >
                    <Dices className="h-3.5 w-3.5" />
                  </button>
                </div>

                <label className="flex cursor-pointer items-center gap-2 text-xs text-[#57564F] dark:text-[#B5B3AB]">
                  <input
                    type="checkbox"
                    checked={useAbc}
                    onChange={(e) => setUseAbc(e.target.checked)}
                    className="accent-[#D97757]"
                  />
                  <span>
                    {isGroovaModel
                      ? "Enable ABC symbolic score CoT before audio synthesis"
                      : "Enable ABC symbolic notation intermediate stage"}
                  </span>
                </label>
              </div>
            </details>

            {error && (
              <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-300">
                {error}
              </div>
            )}

            <button
              type="button"
              disabled={isRunning || (!prompt.trim() && !selectedPreset) || promptBytes > 4096}
              onClick={() => void handleGenerate()}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-[#D97757] px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#C66545] disabled:cursor-not-allowed disabled:opacity-45"
            >
              {isRunning ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {isRunning ? "Composing…" : "Compose Music (⌘+Enter)"}
            </button>
          </aside>

          {/* Right Stage: Live 4-Stage SSE Pipeline + Plan/ABC + Waveform Player + History */}
          <section className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto p-5">
            <div className="w-full space-y-4">
              {/* Step 3: Live 4-Stage Progress & Telemetry Card */}
              <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <div className="mb-3 flex items-center justify-between">
                  <div className="flex items-center gap-2 text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                    <span
                      className={`h-2 w-2 rounded-full ${
                        isRunning
                          ? "animate-pulse bg-[#D97757]"
                          : job?.state === "completed"
                            ? "bg-emerald-500"
                            : "bg-[#B8B5AC]"
                      }`}
                    />
                    <span>3. Generation Pipeline</span>
                  </div>
                  {isRunning && (
                    <button
                      type="button"
                      onClick={() => void handleCancel()}
                      className="inline-flex items-center gap-1 rounded-lg border border-red-500/35 bg-red-500/10 px-2.5 py-1 text-[11px] font-medium text-red-600 hover:bg-red-500/20 dark:text-red-300"
                    >
                      <XCircle className="h-3.5 w-3.5" />
                      Cancel
                    </button>
                  )}
                </div>

                {/* 4-Stage Pipeline Pills */}
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                  {stagePills.map((st) => {
                    const done = activeStep > st.idx || job?.state === "completed";
                    const active = isRunning && activeStep === st.idx;
                    return (
                      <div
                        key={st.label}
                        className={`rounded-xl border px-3 py-1.5 text-center text-xs font-medium transition ${
                          done
                            ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                            : active
                              ? "border-[#D97757] bg-[#D97757]/12 text-[#C66545] dark:text-[#E89174]"
                              : "border-[#E5E2D9] bg-[#FAF9F5] text-[#8C8A82] dark:border-[#2E2E2B] dark:bg-[#141413]"
                        }`}
                      >
                        {st.label}
                      </div>
                    );
                  })}
                </div>

                {/* Progress Bar */}
                <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-[#ECE9DF] dark:bg-[#262624]">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      isRunning ? "shimmer-bar" : "bg-[#D97757]"
                    }`}
                    style={{ width: `${job ? Math.max(2, progressPct) : 0}%` }}
                  />
                </div>

                <div className="mt-2 flex items-center justify-between text-xs text-[#57564F] dark:text-[#B5B3AB]">
                  <span className="truncate">
                    {typeof jobMeta.detail === "string"
                      ? jobMeta.detail
                      : job?.stage ?? "Ready to compose"}
                  </span>
                  <span className="font-mono font-semibold">{progressPct}%</span>
                </div>

                {/* 4-Cell Telemetry Grid */}
                <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
                  <div className="rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] px-3 py-2 dark:border-[#2A2A27] dark:bg-[#141413]">
                    <div className="text-[10px] text-[#8C8A82]">Substep</div>
                    <div className="mt-0.5 truncate font-mono text-xs font-semibold">
                      {typeof jobMeta.phase === "string" ? jobMeta.phase : "—"}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] px-3 py-2 dark:border-[#2A2A27] dark:bg-[#141413]">
                    <div className="text-[10px] text-[#8C8A82]">
                      {isGroovaJob ? "Acoustic Patches" : "Acoustic Tokens"}
                    </div>
                    <div className="mt-0.5 font-mono text-xs font-semibold">
                      {typeof jobMeta.generatedTokens === "number"
                        ? `${jobMeta.generatedTokens} / ${jobMeta.targetTokens ?? "?"}`
                        : "—"}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] px-3 py-2 dark:border-[#2A2A27] dark:bg-[#141413]">
                    <div className="text-[10px] text-[#8C8A82]">Decoded Frames (25Hz)</div>
                    <div className="mt-0.5 font-mono text-xs font-semibold">
                      {typeof jobMeta.decodedFrames === "number"
                        ? jobMeta.decodedFrames
                        : "—"}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] px-3 py-2 dark:border-[#2A2A27] dark:bg-[#141413]">
                    <div className="text-[10px] text-[#8C8A82]">Elapsed / ETA</div>
                    <div className="mt-0.5 font-mono text-xs font-semibold">
                      {elapsedSec > 0 ? `${elapsedSec.toFixed(1)}s` : "—"}
                      {etaSecs !== null ? ` / ~${etaSecs}s` : ""}
                    </div>
                  </div>
                </div>

                {/* Musical Plan & ABC Score Reveal */}
                {(plan || abcScore) && (
                  <div className="mt-3 rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3 text-xs dark:border-[#2E2E2B] dark:bg-[#141413]">
                    {plan && (
                      <>
                        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                          <span className="font-sans font-semibold text-[#141413] dark:text-[#F4F3EE]">
                            Musical Plan:
                          </span>
                          {plan.bpm && (
                            <span className="rounded bg-[#D97757]/15 px-2 py-0.5 text-[#C66545] dark:text-[#E89174]">
                              {plan.bpm} BPM
                            </span>
                          )}
                          {plan.keyscale && (
                            <span className="rounded bg-white px-2 py-0.5 dark:bg-[#222220]">
                              {plan.keyscale}
                            </span>
                          )}
                          {plan.timesignature && (
                            <span className="rounded bg-white px-2 py-0.5 dark:bg-[#222220]">
                              {plan.timesignature}
                            </span>
                          )}
                          {plan.language && (
                            <span className="rounded bg-white px-2 py-0.5 dark:bg-[#222220]">
                              {plan.language}
                            </span>
                          )}
                        </div>
                        {plan.caption && (
                          <p className="mt-1.5 text-[11px] text-[#57564F] dark:text-[#A3A199]">
                            {plan.caption}
                          </p>
                        )}
                      </>
                    )}
                    {abcScore && (
                      <div className={plan ? "mt-2" : ""}>
                        {!plan && (
                          <div className="mb-1.5 font-sans text-[11px] font-semibold text-[#141413] dark:text-[#F4F3EE]">
                            ABC Symbolic Score CoT:
                          </div>
                        )}
                        <pre className="max-h-36 overflow-auto rounded-lg bg-[#161614] p-2.5 font-mono text-[11px] text-[#E7E5DF]">
                          {abcScore}
                        </pre>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Step 4: Mastered Waveform Player + Save to Library + CLI Mirror */}
              <div className="space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                    4. Audition &amp; Export
                  </span>
                  <span className="rounded-full border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-0.5 font-mono text-[10px] text-[#6B6A64] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#9E9C94]">
                    {activeArtMeta.engine === "groova-music"
                      ? `GroovaMusic · 48 kHz Stereo${typeof activeArtMeta.realtimeFactorX === "number" ? ` · ${activeArtMeta.realtimeFactorX.toFixed(2)}× RT` : ""} · Space to play/pause`
                      : "-16 LUFS · 24-bit · 48 kHz · Space to play/pause"}
                  </span>
                </div>

                <WaveformPlayer
                  compact
                  src={activeArtifact?.url ?? null}
                  enableSpaceShortcut={subTab === "studio"}
                  height={84}
                  extraControls={
                    activeArtifact ? (
                      <a
                        href={activeArtifact.url}
                        download={`${saveTitle.trim() || "track"}.wav`}
                        className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-xs font-medium transition hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
                      >
                        <Download className="h-3.5 w-3.5" />
                        Download WAV ({formatBytes(activeArtifact.sizeBytes)})
                      </a>
                    ) : null
                  }
                />

                {activeArtifact && (
                  <div className="flex flex-wrap items-center gap-2 border-t border-[#ECE9DF] pt-3 dark:border-[#2A2A27]">
                    <input
                      value={saveTitle}
                      onChange={(e) => setSaveTitle(e.target.value)}
                      placeholder="Track title…"
                      className="min-w-[180px] flex-1 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-3 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                    />
                    <button
                      type="button"
                      disabled={savingLibrary || !saveTitle.trim()}
                      onClick={() => void handleSaveToLibrary()}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-[#D97757] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[#C66545] disabled:opacity-45"
                    >
                      <BookmarkPlus className="h-3.5 w-3.5" />
                      {savingLibrary ? "Saving…" : "Save to Library"}
                    </button>
                    {savedNotice && (
                      <span className="text-xs font-medium text-emerald-600 dark:text-emerald-400">
                        {savedNotice}
                      </span>
                    )}
                  </div>
                )}

                {/* Equivalent CLI Command Mirror */}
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

              {/* Recent Generated Session History */}
              <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                    Recent Generations ({history.length})
                  </span>
                  <button
                    type="button"
                    onClick={() => void refreshHistory()}
                    className="rounded p-1 text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                  </button>
                </div>
                {history.length === 0 ? (
                  <p className="text-xs text-[#8C8A82]">No generated tracks yet.</p>
                ) : (
                  <div className="grid grid-cols-1 gap-2 xl:grid-cols-2">
                    {history.map((item) => {
                      const m = (item.metadata ?? {}) as Record<string, unknown>;
                      const selected = activeArtifact?.id === item.id;
                      return (
                        <div
                          key={item.id}
                          className={`group flex items-center justify-between gap-2 rounded-xl border px-3 py-2 text-xs transition ${
                            selected
                              ? "border-[#D97757] bg-[#D97757]/10"
                              : "border-[#ECE9DF] bg-[#FAF9F5] hover:border-[#D97757]/40 dark:border-[#2A2A27] dark:bg-[#141413]"
                          }`}
                        >
                          <button
                            type="button"
                            onClick={() => {
                              setActiveArtifact(item);
                              setSaveTitle(item.title.slice(0, 48));
                            }}
                            className="min-w-0 flex-1 text-left"
                          >
                            <div className="truncate font-medium text-[#141413] dark:text-[#F4F3EE]">
                              {item.title}
                            </div>
                            <div className="mt-0.5 font-mono text-[10px] text-[#8C8A82]">
                              {m.engine === "groova-music" ? "Groova · " : ""}
                              {typeof m.bpm === "number" ? `${m.bpm} BPM · ` : ""}
                              {typeof m.realtimeFactorX === "number"
                                ? `${m.realtimeFactorX.toFixed(2)}× RT · `
                                : ""}
                              {typeof m.durationSecs === "number"
                                ? `${m.durationSecs.toFixed(0)}s · `
                                : ""}
                              {formatBytes(item.sizeBytes)} · {formatTimeAgo(item.createdAtUnixS)}
                            </div>
                          </button>
                          <button
                            type="button"
                            title="Delete"
                            onClick={() => void handleDeleteHistory(item.id)}
                            className="rounded p-1 text-[#8C8A82] opacity-0 transition hover:bg-red-500/15 hover:text-red-500 group-hover:opacity-100"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <div className="pb-2 text-center text-[11px] text-[#8C8A82]">
                {isGroovaModel
                  ? "Powered by inclusionAI/GroovaMusic (tensa-groova · Metal NAX / CUDA)"
                  : "Powered by ACE-Music-V1-Flash (ACE Music · acemusic.ai)"}
              </div>
            </div>
          </section>
        </div>
      ) : (
        /* Persistent Song Library View */
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto p-5">
          <div className="w-full space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="relative min-w-[260px] flex-1 max-w-md">
                <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#8C8A82]" />
                <input
                  value={libraryQuery}
                  onChange={(e) => setLibraryQuery(e.target.value)}
                  placeholder="Search saved tracks by title, prompt, or preset…"
                  className="w-full rounded-xl border border-[#E5E2D9] bg-white py-2 pr-3 pl-9 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                />
              </div>
              <button
                type="button"
                onClick={() => void refreshLibrary()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-xs font-medium hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:hover:bg-[#262624]"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Refresh
              </button>
            </div>

            {filteredLibrary.length === 0 ? (
              <div className="rounded-2xl border border-dashed border-[#DFDCD2] bg-white/60 py-16 text-center text-xs text-[#8C8A82] dark:border-[#2E2E2B] dark:bg-[#181816]">
                No saved songs in Library yet. Compose a track in Studio and click{" "}
                <strong>Save to Library</strong>.
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
                {filteredLibrary.map((song) => (
                  <div
                    key={song.id}
                    className="flex flex-col justify-between gap-3 rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                  >
                    <div className="space-y-2">
                      <div className="flex items-start justify-between gap-2">
                        <h3 className="font-serif-editorial text-base font-semibold text-[#141413] dark:text-[#F4F3EE]">
                          {song.title}
                        </h3>
                        <button
                          type="button"
                          title="Delete saved track"
                          onClick={() => void handleDeleteLibrarySong(song.id)}
                          className="rounded p-1 text-[#8C8A82] transition hover:bg-red-500/15 hover:text-red-500"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>

                      <div className="flex flex-wrap gap-1 font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                        {song.bpm && (
                          <span className="rounded bg-[#D97757]/12 px-2 py-0.5 text-[#C66545] dark:text-[#E89174]">
                            {song.bpm} BPM
                          </span>
                        )}
                        {song.keyscale && (
                          <span className="rounded bg-[#F2EFE7] px-2 py-0.5 dark:bg-[#262624]">
                            {song.keyscale}
                          </span>
                        )}
                        <span className="rounded bg-[#F2EFE7] px-2 py-0.5 dark:bg-[#262624]">
                          {song.durationSecs.toFixed(0)}s
                        </span>
                        <span className="rounded bg-[#F2EFE7] px-2 py-0.5 dark:bg-[#262624]">
                          {formatBytes(song.wavBytes)}
                        </span>
                        {song.seed !== undefined && song.seed !== null && (
                          <span className="rounded bg-[#F2EFE7] px-2 py-0.5 dark:bg-[#262624]">
                            seed {song.seed}
                          </span>
                        )}
                      </div>

                      <p className="line-clamp-2 text-xs text-[#57564F] dark:text-[#A3A199]">
                        {song.caption}
                      </p>
                    </div>

                    <div className="space-y-2.5">
                      <audio
                        controls
                        src={`/v1/music/library/${encodeURIComponent(song.id)}/audio.wav`}
                        className="h-9 w-full"
                      />
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => handleRemixSong(song)}
                          className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-[#D97757]/50 bg-[#D97757]/10 px-3 py-1.5 text-xs font-medium text-[#C66545] transition hover:bg-[#D97757]/20 dark:text-[#E89174]"
                        >
                          <RotateCcw className="h-3.5 w-3.5" />
                          Remix in Studio
                        </button>
                        <a
                          href={`/v1/music/library/${encodeURIComponent(song.id)}/audio.wav`}
                          download={`${song.title}.wav`}
                          className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-3 py-1.5 text-xs font-medium transition hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
                        >
                          <Download className="h-3.5 w-3.5" />
                          WAV
                        </a>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
