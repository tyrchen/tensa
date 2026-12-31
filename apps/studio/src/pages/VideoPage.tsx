import {
  Dices,
  Download,
  Film,
  ImagePlus,
  Loader2,
  Play,
  Plus,
  Radio,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
  X,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  cancelRuntimeJob,
  deleteArtifact,
  fetchArtifactMeta,
  fetchHistory,
  formatTimeAgo,
  isTerminalJobState,
  type HistoryEntry,
  type JobRecord,
  type ModelSnapshot,
  type RuntimeStatus,
  subscribeJobEvents,
} from "../runtimeApi";

interface VideoPageProps {
  status: RuntimeStatus | null;
  models: ModelSnapshot[];
  onModelActivity: () => void;
}

type QualityId = "draft" | "balanced" | "cinema";

interface VideoPromptPreset {
  label: string;
  prompt: string;
}

const PROMPT_PRESETS: VideoPromptPreset[] = [
  {
    label: "Neon Rain Alley",
    prompt:
      "Slow dolly shot through a rain-slicked Tokyo alley at night, warm paper lanterns and cyan neon reflections rippling on wet asphalt, gentle steady rainfall and distant city murmur.",
  },
  {
    label: "Macro Espresso",
    prompt:
      "Cinematic macro close-up of rich golden espresso pouring into a warmed ceramic cup, thick tiger-striped crema swirling in slow motion, soft morning window light, crisp pouring sound.",
  },
  {
    label: "Stormy Lighthouse",
    prompt:
      "Dramatic aerial push-in toward a solitary stone lighthouse perched on jagged coastal cliffs as towering ocean waves crash in mist, rotating warm beacon beam cutting through twilight fog, roaring surf.",
  },
  {
    label: "Morning Bamboo",
    prompt:
      "Serene tracking shot gliding through a sunlit Kyoto bamboo forest at dawn, golden shafts of light filtering through swaying green stalks, rustling leaves and gentle wooden wind chimes.",
  },
  {
    label: "Orbital Sunrise",
    prompt:
      "Cinematic wide shot from low Earth orbit looking over the curved horizon as a brilliant blue-gold sunrise illuminates thin cloud bands and glowing city lights below, subtle deep ambient hum.",
  },
];

const LTX_RESOLUTION_OPTIONS = [
  { value: "256x384", label: "256×384 (Fast HD)", h: 256, w: 384 },
  { value: "512x768", label: "512×768 (Cinema)", h: 512, w: 768 },
  { value: "768x512", label: "768×512 (Portrait)", h: 768, w: 512 },
  { value: "512x512", label: "512×512 (Square)", h: 512, w: 512 },
];

const WAN_RESOLUTION_OPTIONS = [
  { value: "768x512", label: "768×512 (3:2 Fast)", w: 768, h: 512 },
  { value: "832x480", label: "832×480 (16:9 480p)", w: 832, h: 480 },
  { value: "480x832", label: "480×832 (9:16 Vertical)", w: 480, h: 832 },
  { value: "1280x704", label: "1280×704 (16:9 720p)", w: 1280, h: 704 },
  { value: "512x512", label: "512×512 (Square)", w: 512, h: 512 },
];

const LTX_FRAME_OPTIONS = [
  { frames: 17, label: "17 (0.7s)" },
  { frames: 25, label: "25 (1.0s)" },
  { frames: 49, label: "49 (2.0s)" },
  { frames: 97, label: "97 (4.0s)" },
  { frames: 121, label: "121 (5.0s)" },
];

const WAN_FRAME_OPTIONS = [
  { frames: 17, label: "17f (~1.1s)" },
  { frames: 33, label: "33f (~2.1s)" },
  { frames: 49, label: "49f (~3.1s)" },
  { frames: 65, label: "65f (~4.1s)" },
  { frames: 81, label: "81f (~5.1s)" },
  { frames: 97, label: "97f (~6.1s)" },
];

const WAN_STEP_OPTIONS = [
  { steps: 4, label: "4 (Ultra-fast LoRA)" },
  { steps: 6, label: "6 (Fast LoRA)" },
  { steps: 8, label: "8 (Balanced LoRA)" },
  { steps: 20, label: "20 (Standard)" },
  { steps: 30, label: "30 (High Quality)" },
];

const MOVIEROLL_RESOLUTION_OPTIONS = [
  { value: "864x480", label: "864×480 (16:9 480p Native)", w: 864, h: 480 },
  { value: "480x864", label: "480×864 (9:16 Vertical)", w: 480, h: 864 },
  { value: "640x640", label: "640×640 (1:1 Square)", w: 640, h: 640 },
  { value: "768x512", label: "768×512 (3:2 Fast)", w: 768, h: 512 },
];

const MOVIEROLL_FRAME_OPTIONS = [
  { frames: 49, label: "49f (3.1s · Preview)" },
  { frames: 81, label: "81f (5.1s)" },
  { frames: 161, label: "161f (10.1s · Standard)" },
  { frames: 321, label: "321f (20.1s)" },
  { frames: 481, label: "481f (30.1s)" },
  { frames: 961, label: "961f (60.1s · Long-Form)" },
];

const MOVIEROLL_EVENT_PRESETS: { label: string; events: string[] }[] = [
  {
    label: "2-Scene: Cafe → Rainy Street",
    events: [
      "A traveler sips warm espresso by a fogged cafe window in Kyoto at dusk, soft amber bokeh reflections.",
      "She steps outside under a clear umbrella as neon paper lanterns shimmer across rain-slicked cobblestones.",
    ],
  },
  {
    label: "3-Scene: Dawn → Market → Night",
    events: [
      "Golden sunrise breaks over misty terracotta rooftops as swallows circle the quiet harbour.",
      "Camera glides through a lively morning spice market with colourful woven baskets and rising steam.",
      "Twilight falls over the waterfront as warm string lights flicker on and fishing boats bob gently.",
    ],
  },
];

const CTX_OPTIONS = [256, 512, 1024];

interface VideoMeta {
  modelFamily?: string;
  variant?: string;
  samplingMode?: string;
  prompt?: string;
  events?: string[];
  eventsCount?: number;
  width?: number;
  height?: number;
  numFrames?: number;
  chunksEmitted?: number;
  kvRecomputeCount?: number;
  frameRate?: number;
  steps?: number;
  guidanceScale?: number;
  seed?: number;
  twoStage?: boolean;
  fastStage2?: boolean;
  textContextLen?: number;
  enableAudio?: boolean;
  hasFirstFrame?: boolean;
  streamPlayback?: boolean;
  generationSecs?: number;
  deviceName?: string;
  metal4Nax?: boolean;
}

function parseVideoMeta(raw?: Record<string, unknown>): VideoMeta {
  if (!raw) return {};
  return {
    modelFamily: typeof raw.modelFamily === "string" ? raw.modelFamily : undefined,
    variant: typeof raw.variant === "string" ? raw.variant : undefined,
    samplingMode: typeof raw.samplingMode === "string" ? raw.samplingMode : undefined,
    prompt: typeof raw.prompt === "string" ? raw.prompt : undefined,
    events: Array.isArray(raw.events)
      ? raw.events.filter((item): item is string => typeof item === "string")
      : undefined,
    eventsCount: typeof raw.eventsCount === "number" ? raw.eventsCount : undefined,
    width: typeof raw.width === "number" ? raw.width : undefined,
    height: typeof raw.height === "number" ? raw.height : undefined,
    numFrames: typeof raw.numFrames === "number" ? raw.numFrames : undefined,
    chunksEmitted: typeof raw.chunksEmitted === "number" ? raw.chunksEmitted : undefined,
    kvRecomputeCount:
      typeof raw.kvRecomputeCount === "number" ? raw.kvRecomputeCount : undefined,
    frameRate: typeof raw.frameRate === "number" ? raw.frameRate : undefined,
    steps: typeof raw.steps === "number" ? raw.steps : undefined,
    guidanceScale: typeof raw.guidanceScale === "number" ? raw.guidanceScale : undefined,
    seed: typeof raw.seed === "number" ? raw.seed : undefined,
    twoStage: typeof raw.twoStage === "boolean" ? raw.twoStage : undefined,
    fastStage2: typeof raw.fastStage2 === "boolean" ? raw.fastStage2 : undefined,
    textContextLen: typeof raw.textContextLen === "number" ? raw.textContextLen : undefined,
    enableAudio: typeof raw.enableAudio === "boolean" ? raw.enableAudio : undefined,
    hasFirstFrame: typeof raw.hasFirstFrame === "boolean" ? raw.hasFirstFrame : undefined,
    streamPlayback: typeof raw.streamPlayback === "boolean" ? raw.streamPlayback : undefined,
    generationSecs: typeof raw.generationSecs === "number" ? raw.generationSecs : undefined,
    deviceName: typeof raw.deviceName === "string" ? raw.deviceName : undefined,
    metal4Nax: typeof raw.metal4Nax === "boolean" ? raw.metal4Nax : undefined,
  };
}

function resolveStagePhase(stageKey: string): 0 | 1 | 2 | 3 {
  const s = stageKey.toLowerCase();
  if (s.includes("done") || s === "completed") return 3;
  if (s.includes("stage_c") || s.includes("decode") || s.includes("mux") || s.includes("vae")) {
    return 2;
  }
  if (
    s.includes("stage_b") ||
    s.includes("dit") ||
    s.includes("denois") ||
    s.includes("rolling") ||
    s.includes("kv_recompute") ||
    s.includes("upscale")
  ) {
    return 1;
  }
  return 0;
}

export function VideoPage({ status, models, onModelActivity }: VideoPageProps) {
  const videoModels = useMemo(
    () => models.filter((m) => m.descriptor.capabilities.includes("video")),
    [models],
  );

  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const activeModel = useMemo(
    () => videoModels.find((m) => m.descriptor.id === selectedModelId) ?? videoModels[0] ?? null,
    [videoModels, selectedModelId],
  );
  const activeModelId = activeModel?.descriptor.id ?? selectedModelId;
  const isMovieRollModel =
    activeModel?.descriptor.family === "movieroll" ||
    activeModelId.toLowerCase().startsWith("movieroll");
  const isWanModel =
    !isMovieRollModel &&
    (activeModel?.descriptor.family === "wan" || activeModelId.toLowerCase().startsWith("wan"));
  const isWan5b = activeModelId.toLowerCase().includes("5b");

  useEffect(() => {
    if (!selectedModelId && videoModels.length > 0) {
      setSelectedModelId(videoModels[0].descriptor.id);
    }
  }, [selectedModelId, videoModels]);

  // Shared state
  const [prompt, setPrompt] = useState(PROMPT_PRESETS[0].prompt);
  const [seed, setSeed] = useState(42);
  const [firstFrameDataUrl, setFirstFrameDataUrl] = useState<string | null>(null);
  const [firstFrameName, setFirstFrameName] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // LTX-2.5 state
  const [quality, setQuality] = useState<QualityId>("balanced");
  const [stage1Height, setStage1Height] = useState(256);
  const [stage1Width, setStage1Width] = useState(384);
  const [ltxFrames, setLtxFrames] = useState(49);
  const [ltxFps] = useState(24);
  const [textContextLen, setTextContextLen] = useState(256);
  const [twoStage, setTwoStage] = useState(true);
  const [fastStage2, setFastStage2] = useState(true);
  const [enableAudio, setEnableAudio] = useState(true);

  // Wan 2.2 state
  const [wanWidth, setWanWidth] = useState(768);
  const [wanHeight, setWanHeight] = useState(512);
  const [wanFrames, setWanFrames] = useState(65);
  const [wanFps, setWanFps] = useState(16);
  const [wanSteps, setWanSteps] = useState(8);
  const [wanGuidanceScale, setWanGuidanceScale] = useState(1.0);
  const [wanShift, setWanShift] = useState(5.0);
  const [wanNegativePrompt, setWanNegativePrompt] = useState("");
  const [showNegPrompt, setShowNegPrompt] = useState(false);

  // MovieRoll state
  const [mrWidth, setMrWidth] = useState(864);
  const [mrHeight, setMrHeight] = useState(480);
  const [mrFrames, setMrFrames] = useState(161);
  const [mrFps, setMrFps] = useState(16);
  const [mrStreamPlayback, setMrStreamPlayback] = useState(true);
  const [mrMultiEvent, setMrMultiEvent] = useState(false);
  const [mrEvents, setMrEvents] = useState<string[]>(MOVIEROLL_EVENT_PRESETS[0].events);
  const [mrContextNoise, setMrContextNoise] = useState("");
  const [mrNegativePrompt, setMrNegativePrompt] = useState("");
  const [showMrAdvanced, setShowMrAdvanced] = useState(false);

  // Sync sensible defaults when toggling between Wan A14B FP8 (LoRA), Wan TI2V-5B, and MovieRoll
  const handleSelectModel = (nextId: string) => {
    setSelectedModelId(nextId);
    const low = nextId.toLowerCase();
    if (low.startsWith("movieroll")) {
      setMrWidth(864);
      setMrHeight(480);
      setMrFps(16);
    } else if (low.startsWith("wan")) {
      if (low.includes("5b")) {
        setWanSteps(20);
        setWanGuidanceScale(5.0);
        setWanFps(24);
      } else {
        setWanSteps(8);
        setWanGuidanceScale(1.0);
        setWanFps(16);
      }
    }
  };

  const [job, setJob] = useState<JobRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [selectedEntry, setSelectedEntry] = useState<HistoryEntry | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);

  const refreshHistory = useCallback(async () => {
    const items = await fetchHistory("video", 40);
    setHistory(items);
    setSelectedEntry((cur) => {
      if (!cur) return items[0] ?? null;
      return items.find((i) => i.id === cur.id) ?? items[0] ?? null;
    });
  }, []);

  useEffect(() => {
    void refreshHistory();
    return () => {
      unsubRef.current?.();
    };
  }, [refreshHistory]);

  const applyQualityPreset = (preset: QualityId) => {
    setQuality(preset);
    if (preset === "draft") {
      setStage1Height(256);
      setStage1Width(384);
      setTwoStage(false);
      setFastStage2(true);
      setTextContextLen(256);
    } else if (preset === "balanced") {
      setStage1Height(256);
      setStage1Width(384);
      setTwoStage(true);
      setFastStage2(true);
      setTextContextLen(256);
    } else {
      setStage1Height(512);
      setStage1Width(768);
      setTwoStage(true);
      setFastStage2(false);
      setTextContextLen(1024);
    }
  };

  const handleImageFile = (file: File | null) => {
    if (!file) return;
    if (file.size > 12 * 1024 * 1024) {
      setError("First-frame image must be <= 12 MiB.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setFirstFrameDataUrl(reader.result);
        setFirstFrameName(file.name);
        setError(null);
      }
    };
    reader.onerror = () => setError("Failed to read selected image file.");
    reader.readAsDataURL(file);
  };

  const clearFirstFrame = () => {
    setFirstFrameDataUrl(null);
    setFirstFrameName(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const finalWidth = isMovieRollModel
    ? mrWidth
    : isWanModel
      ? wanWidth
      : twoStage
        ? stage1Width * 2
        : stage1Width;
  const finalHeight = isMovieRollModel
    ? mrHeight
    : isWanModel
      ? wanHeight
      : twoStage
        ? stage1Height * 2
        : stage1Height;
  const activeFrames = isMovieRollModel ? mrFrames : isWanModel ? wanFrames : ltxFrames;
  const activeFps = isMovieRollModel ? mrFps : isWanModel ? wanFps : ltxFps;
  const durationSecs = (activeFrames / activeFps).toFixed(1);

  const isRunning =
    job !== null &&
    (job.state === "queued" || job.state === "loading_model" || job.state === "running");
  const activeMrEvents = useMemo(
    () => mrEvents.map((s) => s.trim()).filter(Boolean),
    [mrEvents],
  );
  const canGenerate = isMovieRollModel && mrMultiEvent
    ? activeMrEvents.length > 0
    : prompt.trim().length > 0;

  const handleGenerate = useCallback(async () => {
    if (!canGenerate || isRunning) return;
    const trimmed = prompt.trim();
    setError(null);
    unsubRef.current?.();
    try {
      const parsedContextNoise =
        mrContextNoise.trim() === "" ? undefined : Number(mrContextNoise.trim());
      if (
        isMovieRollModel &&
        parsedContextNoise !== undefined &&
        (!Number.isFinite(parsedContextNoise) || parsedContextNoise < 0 || parsedContextNoise >= 1)
      ) {
        throw new Error("Context noise sigma must be within [0.0, 1.0).");
      }

      const payload: Record<string, unknown> = isMovieRollModel
        ? {
            model: activeModelId || undefined,
            prompt: mrMultiEvent ? (activeMrEvents[0] ?? "") : trimmed,
            ...(mrMultiEvent ? { events: activeMrEvents } : {}),
            width: mrWidth,
            height: mrHeight,
            numFrames: mrFrames,
            frameRate: mrFps,
            seed,
            streamPlayback: mrStreamPlayback,
            ...(parsedContextNoise !== undefined ? { contextNoise: parsedContextNoise } : {}),
            ...(mrNegativePrompt.trim() ? { negativePrompt: mrNegativePrompt.trim() } : {}),
            ...(firstFrameDataUrl ? { image: firstFrameDataUrl } : {}),
          }
        : isWanModel
          ? {
              model: activeModelId || undefined,
              prompt: trimmed,
              width: wanWidth,
              height: wanHeight,
              numFrames: wanFrames,
              frameRate: wanFps,
              steps: wanSteps,
              guidanceScale: wanGuidanceScale,
              shift: wanShift,
              seed,
              ...(wanNegativePrompt.trim() ? { negativePrompt: wanNegativePrompt.trim() } : {}),
              ...(firstFrameDataUrl ? { image: firstFrameDataUrl } : {}),
            }
          : {
              model: activeModelId || undefined,
              prompt: trimmed,
              quality,
              stage1Width,
              stage1Height,
              numFrames: ltxFrames,
              frameRate: ltxFps,
              seed,
              twoStage,
              fastStage2,
              textContextLen,
              enableAudio,
              ...(firstFrameDataUrl ? { image: firstFrameDataUrl } : {}),
            };

      const resp = await fetch("/v1/videos/generations", {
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
      onModelActivity();

      unsubRef.current = subscribeJobEvents(
        created.id,
        (updated) => {
          setJob(updated);
          if (isTerminalJobState(updated.state)) {
            onModelActivity();
            if (updated.state === "completed" && updated.artifactId) {
              void fetchArtifactMeta(updated.artifactId).then((entry) => {
                if (entry) setSelectedEntry(entry);
                void refreshHistory();
              });
            } else if (updated.state === "failed") {
              setError(updated.error ?? "Video generation failed");
            }
          }
        },
        (errMsg) => setError(errMsg),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [
    canGenerate,
    prompt,
    isRunning,
    isMovieRollModel,
    mrMultiEvent,
    activeMrEvents,
    mrWidth,
    mrHeight,
    mrFrames,
    mrFps,
    mrStreamPlayback,
    mrContextNoise,
    mrNegativePrompt,
    isWanModel,
    activeModelId,
    wanWidth,
    wanHeight,
    wanFrames,
    wanFps,
    wanSteps,
    wanGuidanceScale,
    wanShift,
    wanNegativePrompt,
    firstFrameDataUrl,
    quality,
    stage1Width,
    stage1Height,
    ltxFrames,
    ltxFps,
    seed,
    twoStage,
    fastStage2,
    textContextLen,
    enableAudio,
    onModelActivity,
    refreshHistory,
  ]);

  const handleCancel = async () => {
    if (!job) return;
    await cancelRuntimeJob(job.id);
    unsubRef.current?.();
    onModelActivity();
  };

  const handleDeleteEntry = async (id: string) => {
    try {
      await deleteArtifact(id);
      await refreshHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleReuseSeed = (entry: HistoryEntry) => {
    const meta = parseVideoMeta(entry.metadata);
    if (meta.prompt) setPrompt(meta.prompt);
    else if (entry.title) setPrompt(entry.title);
    if (typeof meta.seed === "number") setSeed(meta.seed);
    if (meta.modelFamily === "movieroll") {
      if (typeof meta.numFrames === "number") setMrFrames(meta.numFrames);
      if (typeof meta.width === "number") setMrWidth(meta.width);
      if (typeof meta.height === "number") setMrHeight(meta.height);
      if (typeof meta.frameRate === "number") setMrFps(meta.frameRate);
      if (typeof meta.streamPlayback === "boolean") setMrStreamPlayback(meta.streamPlayback);
      if (meta.events && meta.events.length > 1) {
        setMrMultiEvent(true);
        setMrEvents(meta.events);
      } else {
        setMrMultiEvent(false);
      }
    } else if (meta.modelFamily === "wan") {
      if (typeof meta.numFrames === "number") setWanFrames(meta.numFrames);
      if (typeof meta.width === "number") setWanWidth(meta.width);
      if (typeof meta.height === "number") setWanHeight(meta.height);
      if (typeof meta.steps === "number") setWanSteps(meta.steps);
      if (typeof meta.guidanceScale === "number") setWanGuidanceScale(meta.guidanceScale);
    } else {
      if (typeof meta.numFrames === "number") setLtxFrames(meta.numFrames);
      if (typeof meta.enableAudio === "boolean") setEnableAudio(meta.enableAudio);
      if (typeof meta.twoStage === "boolean") setTwoStage(meta.twoStage);
      if (typeof meta.fastStage2 === "boolean") setFastStage2(meta.fastStage2);
      if (typeof meta.textContextLen === "number") setTextContextLen(meta.textContextLen);
    }
  };

  const jobMeta = (job?.metadata ?? {}) as Record<string, unknown>;
  const stageKey = typeof jobMeta.stageKey === "string" ? jobMeta.stageKey : job?.stage ?? "";
  const activePhase = resolveStagePhase(stageKey);
  const progressPct = Math.round((job?.progress ?? 0) * 100);
  const progressMessage =
    typeof jobMeta.message === "string" ? jobMeta.message : job?.stage ?? "Starting…";
  const elapsedSecs =
    typeof jobMeta.elapsedSecs === "number" ? jobMeta.elapsedSecs.toFixed(1) : null;
  const gpuMib =
    typeof jobMeta.gpuAllocatedMib === "number"
      ? (jobMeta.gpuAllocatedMib / 1024).toFixed(2)
      : null;
  const liveFramesEmitted =
    typeof jobMeta.framesEmitted === "number" ? jobMeta.framesEmitted : 0;
  const liveStreamUrl =
    isRunning &&
    isMovieRollModel &&
    typeof jobMeta.streamUrl === "string" &&
    liveFramesEmitted > 0
      ? jobMeta.streamUrl
      : null;

  const selectedMeta = parseVideoMeta(selectedEntry?.metadata);
  const progressStages = isMovieRollModel
    ? [
        { idx: 0, label: "Stage A · Qwen2.5-VL + ByT5" },
        { idx: 1, label: "Stage B · Rolling 54L DiT + HieraKV" },
        { idx: 2, label: "Stage C · 3D VAE & fMP4" },
      ]
    : isWanModel
      ? [
          { idx: 0, label: "Stage A · UMT5-XXL FP8" },
          { idx: 1, label: isWan5b ? "Stage B · Wan 5B DiT" : "Stage B · Wan A14B MoE" },
          { idx: 2, label: "Stage C · 3D VAE & MP4" },
        ]
      : [
          { idx: 0, label: "Stage A · Gemma 4 12B" },
          { idx: 1, label: "Stage B · 22B DiT" },
          { idx: 2, label: "Stage C · VAE & MP4" },
        ];

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 flex-col overflow-hidden bg-[#FAF9F5] dark:bg-[#141413]">
      {/* Full-width 3-column Cinema Workbench: Controls | Cinema Stage | Gallery */}
      <div className="grid min-h-0 flex-1 grid-cols-1 overflow-hidden lg:grid-cols-[360px_minmax(0,1fr)_310px]">
        {/* Left Column: Generation Controls */}
        <aside className="flex min-h-0 flex-col overflow-y-auto border-b border-[#E5E2D9] bg-[#F5F3EC]/70 p-4 lg:border-r lg:border-b-0 dark:border-[#2A2A27] dark:bg-[#181816]">
          <div className="mb-3 flex items-start justify-between gap-2">
            <div>
              <h1 className="font-serif-editorial text-lg font-semibold tracking-tight text-[#141413] dark:text-[#F4F3EE]">
                {isMovieRollModel
                  ? "MovieRoll Studio"
                  : isWanModel
                    ? "Wan 2.2 Video Studio"
                    : "Video Studio"}
              </h1>
              <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                {isMovieRollModel
                  ? "Rolling 54L MMDiT · HieraKV Long-Form T2V / I2V / Multi-Event (10–60s)"
                  : isWanModel
                    ? isWan5b
                      ? "Apache 2.0 TI2V-5B · 48ch 16× 3D VAE"
                      : "Apache 2.0 A14B MoE FP8 · Native Ada/Metal I2V & T2V"
                    : "Joint 22B DiT video + synchronized 48 kHz stereo audio"}
              </p>
            </div>
          </div>

          {/* Model Selector */}
          <div className="mb-3 space-y-1">
            <label className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
              Video Model
            </label>
            {videoModels.length > 0 ? (
              <select
                value={activeModelId}
                onChange={(e) => handleSelectModel(e.target.value)}
                className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
              >
                {videoModels.map((m) => (
                  <option key={m.descriptor.id} value={m.descriptor.id}>
                    {m.descriptor.id} ({m.state})
                  </option>
                ))}
              </select>
            ) : (
              <div className="rounded-lg border border-dashed border-[#DFDCD2] bg-white/60 px-2.5 py-2 text-[11px] text-[#6B6A64] dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#9E9C94]">
                No video model cached. Run{" "}
                <code className="font-mono text-[#C66545]">tensa pull movieroll-t2v-int8</code>,{" "}
                <code className="font-mono text-[#C66545]">tensa pull wan-2.2-fp8</code>, or{" "}
                <code className="font-mono text-[#C66545]">tensa pull ltx</code>.
              </div>
            )}
          </div>

          {/* First-Frame Image Upload (I2V Conditioning) */}
          <div className="mb-3 space-y-1.5">
            <div className="flex items-center justify-between">
              <label className="text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
                First Frame (Optional I2V)
              </label>
              {firstFrameDataUrl && (
                <button
                  type="button"
                  onClick={clearFirstFrame}
                  className="inline-flex items-center gap-1 text-[10px] font-medium text-[#C66545] hover:underline"
                >
                  <X className="h-3 w-3" />
                  Clear
                </button>
              )}
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              onChange={(e) => handleImageFile(e.target.files?.[0] ?? null)}
              className="hidden"
            />
            {firstFrameDataUrl ? (
              <div className="relative overflow-hidden rounded-xl border border-[#D97757]/50 bg-black">
                <img
                  src={firstFrameDataUrl}
                  alt="I2V first frame"
                  className="h-28 w-full object-cover"
                />
                <div className="flex items-center justify-between bg-zinc-950/85 px-2.5 py-1 text-[10px] text-zinc-300">
                  <span className="truncate font-mono">{firstFrameName ?? "first_frame"}</span>
                  <span className="rounded bg-[#D97757]/25 px-1.5 py-0.5 font-mono text-[#F4B49E]">
                    I2V Active
                  </span>
                </div>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex w-full items-center justify-center gap-2 rounded-xl border border-dashed border-[#DFDCD2] bg-white/80 px-3 py-2.5 text-xs text-[#6B6A64] transition hover:border-[#D97757]/60 hover:text-[#141413] dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
              >
                <ImagePlus className="h-4 w-4 text-[#D97757]" />
                <span>Upload first-frame image (PNG / JPEG / WebP)</span>
              </button>
            )}
          </div>

          {/* Prompt / Multi-Event Storyboard + Presets */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <label className="text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
                  {isMovieRollModel && mrMultiEvent ? "Scene Events" : "Prompt"}
                </label>
                {isMovieRollModel && (
                  <div className="inline-flex rounded-lg border border-[#E5E2D9] bg-white p-0.5 text-[10px] dark:border-[#2E2E2B] dark:bg-[#141413]">
                    <button
                      type="button"
                      onClick={() => setMrMultiEvent(false)}
                      className={`rounded-md px-1.5 py-0.5 font-medium transition ${
                        !mrMultiEvent
                          ? "bg-[#D97757] text-white"
                          : "text-[#6B6A64] dark:text-[#9E9C94]"
                      }`}
                    >
                      Single
                    </button>
                    <button
                      type="button"
                      onClick={() => setMrMultiEvent(true)}
                      className={`rounded-md px-1.5 py-0.5 font-medium transition ${
                        mrMultiEvent
                          ? "bg-[#D97757] text-white"
                          : "text-[#6B6A64] dark:text-[#9E9C94]"
                      }`}
                    >
                      Multi-Event
                    </button>
                  </div>
                )}
              </div>
              <span className="font-mono text-[10px] text-[#8C8A82]">⌘+Enter to generate</span>
            </div>

            {isMovieRollModel && mrMultiEvent ? (
              <div className="space-y-2">
                {mrEvents.map((ev, idx) => (
                  <div key={idx} className="space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[10px] font-semibold text-[#C66545]">
                        Event {idx + 1}
                      </span>
                      {mrEvents.length > 1 && (
                        <button
                          type="button"
                          onClick={() =>
                            setMrEvents((prev) => prev.filter((_, i) => i !== idx))
                          }
                          className="text-[10px] text-[#8C8A82] hover:text-red-500"
                        >
                          Remove
                        </button>
                      )}
                    </div>
                    <textarea
                      rows={2}
                      value={ev}
                      onChange={(e) => {
                        const next = e.target.value;
                        setMrEvents((prev) => prev.map((item, i) => (i === idx ? next : item)));
                      }}
                      onKeyDown={(e) => {
                        if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                          e.preventDefault();
                          void handleGenerate();
                        }
                      }}
                      placeholder={`Describe scene ${idx + 1}...`}
                      className="w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-xs leading-relaxed text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
                    />
                  </div>
                ))}
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setMrEvents((prev) => [...prev, ""])}
                    className="inline-flex items-center gap-1 rounded-full border border-[#D97757]/50 bg-[#D97757]/10 px-2.5 py-1 text-[11px] font-medium text-[#C66545] transition hover:bg-[#D97757]/20"
                  >
                    <Plus className="h-3 w-3" />
                    Add Event
                  </button>
                  {MOVIEROLL_EVENT_PRESETS.map((preset) => (
                    <button
                      key={preset.label}
                      type="button"
                      onClick={() => setMrEvents(preset.events)}
                      className="rounded-full border border-[#E5E2D9] bg-white px-2.5 py-1 text-[11px] text-[#57564F] transition hover:border-[#D97757]/60 hover:text-[#141413] dark:border-[#2E2E2B] dark:bg-[#20201E] dark:text-[#B5B3AB]"
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <>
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
                  placeholder="Describe camera motion, lighting, subject, and action..."
                  className="w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-2.5 text-xs leading-relaxed text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
                />
                <div className="flex flex-wrap gap-1.5">
                  {PROMPT_PRESETS.map((p) => (
                    <button
                      key={p.label}
                      type="button"
                      onClick={() => setPrompt(p.prompt)}
                      className="rounded-full border border-[#E5E2D9] bg-white px-2.5 py-1 text-[11px] text-[#57564F] transition hover:border-[#D97757]/60 hover:text-[#141413] dark:border-[#2E2E2B] dark:bg-[#20201E] dark:text-[#B5B3AB] dark:hover:border-[#D97757]/60 dark:hover:text-[#F4F3EE]"
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </>
            )}
          </div>

          {isMovieRollModel ? (
            /* MovieRoll Controls */
            <>
              <div className="mt-4 grid grid-cols-2 gap-2.5">
                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Resolution
                  </span>
                  <select
                    value={`${mrWidth}x${mrHeight}`}
                    onChange={(e) => {
                      const found = MOVIEROLL_RESOLUTION_OPTIONS.find(
                        (r) => r.value === e.target.value,
                      );
                      if (found) {
                        setMrWidth(found.w);
                        setMrHeight(found.h);
                      }
                    }}
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    {MOVIEROLL_RESOLUTION_OPTIONS.map((r) => (
                      <option key={r.value} value={r.value}>
                        {r.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Duration (16k+1)
                  </span>
                  <select
                    value={mrFrames}
                    onChange={(e) => setMrFrames(Number(e.target.value))}
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    {MOVIEROLL_FRAME_OPTIONS.map((f) => (
                      <option key={f.frames} value={f.frames}>
                        {f.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Frame Rate
                  </span>
                  <select
                    value={mrFps}
                    onChange={(e) => setMrFps(Number(e.target.value))}
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    <option value={16}>16 fps (MovieRoll Native)</option>
                    <option value={24}>24 fps (Cinema)</option>
                  </select>
                </label>

                <div className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Seed
                  </span>
                  <div className="flex gap-1">
                    <input
                      type="number"
                      value={seed}
                      onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))}
                      className="min-w-0 flex-1 rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                    />
                    <button
                      type="button"
                      title="Randomize seed"
                      onClick={() => setSeed(Math.floor(Math.random() * 1_000_000))}
                      className="inline-flex items-center justify-center rounded-lg border border-[#E5E2D9] bg-white px-2 text-[#57564F] transition hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#B5B3AB]"
                    >
                      <Dices className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              </div>

              <label className="mt-3 flex cursor-pointer items-start justify-between gap-2 rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <div>
                  <div className="text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                    Live Fragmented MP4 Streaming
                  </div>
                  <div className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                    Stream completed rolling chunks progressively while generating (&gt;=12 GB VRAM)
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={mrStreamPlayback}
                  onChange={(e) => setMrStreamPlayback(e.target.checked)}
                  className="mt-0.5 accent-[#D97757]"
                />
              </label>

              <div className="mt-2.5">
                <button
                  type="button"
                  onClick={() => setShowMrAdvanced((v) => !v)}
                  className="text-[11px] font-medium text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
                >
                  {showMrAdvanced
                    ? "▾ Hide Advanced (Context Noise / Negative Prompt)"
                    : "▸ Advanced (Context Noise / Negative Prompt)"}
                </button>
                {showMrAdvanced && (
                  <div className="mt-2 space-y-2">
                    <label className="block space-y-1">
                      <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                        Context Noise σ (blank = model default)
                      </span>
                      <input
                        type="number"
                        min={0}
                        max={0.95}
                        step={0.05}
                        placeholder="Auto (0.15 I2V / 0.0 T2V)"
                        value={mrContextNoise}
                        onChange={(e) => setMrContextNoise(e.target.value)}
                        className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                      />
                    </label>
                    <textarea
                      rows={2}
                      value={mrNegativePrompt}
                      onChange={(e) => setMrNegativePrompt(e.target.value)}
                      placeholder="Optional negative prompt (MovieRoll-Base Anneal-CFG)..."
                      className="w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
                    />
                  </div>
                )}
              </div>

              <div className="mt-3 flex items-center justify-between rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-[11px] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <span className="font-medium text-[#6B6A64] dark:text-[#9E9C94]">Final Output</span>
                <span className="font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  {finalWidth}×{finalHeight} · {mrFrames}f ({durationSecs}s) ·{" "}
                  {mrMultiEvent ? `${activeMrEvents.length} events` : firstFrameDataUrl ? "I2V" : "T2V"}
                  {mrStreamPlayback ? " · fMP4" : ""}
                </span>
              </div>
            </>
          ) : isWanModel ? (
            /* Wan 2.2 Controls */
            <>
              <div className="mt-4 grid grid-cols-2 gap-2.5">
                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Resolution
                  </span>
                  <select
                    value={`${wanWidth}x${wanHeight}`}
                    onChange={(e) => {
                      const found = WAN_RESOLUTION_OPTIONS.find((r) => r.value === e.target.value);
                      if (found) {
                        setWanWidth(found.w);
                        setWanHeight(found.h);
                      }
                    }}
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    {WAN_RESOLUTION_OPTIONS.map((r) => (
                      <option key={r.value} value={r.value}>
                        {r.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Frames (4k+1)
                  </span>
                  <select
                    value={wanFrames}
                    onChange={(e) => setWanFrames(Number(e.target.value))}
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    {WAN_FRAME_OPTIONS.map((f) => (
                      <option key={f.frames} value={f.frames}>
                        {f.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Steps
                  </span>
                  <select
                    value={wanSteps}
                    onChange={(e) => setWanSteps(Number(e.target.value))}
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    {WAN_STEP_OPTIONS.map((s) => (
                      <option key={s.steps} value={s.steps}>
                        {s.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    CFG Guidance
                  </span>
                  <input
                    type="number"
                    min={1.0}
                    max={12.0}
                    step={0.5}
                    value={wanGuidanceScale}
                    onChange={(e) =>
                      setWanGuidanceScale(Math.max(1.0, Number(e.target.value) || 1.0))
                    }
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  />
                </label>

                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Frame Rate
                  </span>
                  <select
                    value={wanFps}
                    onChange={(e) => setWanFps(Number(e.target.value))}
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    <option value={16}>16 fps (Wan 2.2)</option>
                    <option value={24}>24 fps (Cinema)</option>
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Flow Shift
                  </span>
                  <input
                    type="number"
                    min={1.0}
                    max={12.0}
                    step={0.5}
                    value={wanShift}
                    onChange={(e) => setWanShift(Math.max(0.5, Number(e.target.value) || 5.0))}
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  />
                </label>
              </div>

              <div className="mt-2.5 space-y-1">
                <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                  Seed
                </span>
                <div className="flex gap-1">
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))}
                    className="min-w-0 flex-1 rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  />
                  <button
                    type="button"
                    title="Randomize seed"
                    onClick={() => setSeed(Math.floor(Math.random() * 1_000_000))}
                    className="inline-flex items-center justify-center rounded-lg border border-[#E5E2D9] bg-white px-2 text-[#57564F] transition hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#B5B3AB]"
                  >
                    <Dices className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              <div className="mt-2.5">
                <button
                  type="button"
                  onClick={() => setShowNegPrompt((v) => !v)}
                  className="text-[11px] font-medium text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
                >
                  {showNegPrompt ? "▾ Hide Negative Prompt" : "▸ Custom Negative Prompt (CFG > 1)"}
                </button>
                {showNegPrompt && (
                  <textarea
                    rows={2}
                    value={wanNegativePrompt}
                    onChange={(e) => setWanNegativePrompt(e.target.value)}
                    placeholder="Leave blank to use Wan 2.2 default negative prompt..."
                    className="mt-1.5 w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
                  />
                )}
              </div>

              <div className="mt-3 flex items-center justify-between rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-[11px] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <span className="font-medium text-[#6B6A64] dark:text-[#9E9C94]">Final Output</span>
                <span className="font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  {finalWidth}×{finalHeight} · {wanFrames}f ({durationSecs}s) · {wanSteps} steps ·{" "}
                  {firstFrameDataUrl ? "I2V" : "T2V"}
                </span>
              </div>
            </>
          ) : (
            /* LTX-2.5 Controls */
            <>
              <div className="mt-4 space-y-1.5">
                <label className="text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
                  Quality / Speed Preset
                </label>
                <div className="grid grid-cols-3 gap-1.5">
                  {(
                    [
                      { id: "draft", title: "Draft", sub: "384×256 · 1-Stage" },
                      { id: "balanced", title: "Balanced", sub: "768×512 · 2-Step" },
                      { id: "cinema", title: "Cinema", sub: "1536×1024 · Full" },
                    ] as const
                  ).map((q) => {
                    const active = quality === q.id;
                    return (
                      <button
                        key={q.id}
                        type="button"
                        onClick={() => applyQualityPreset(q.id)}
                        className={`rounded-xl border px-2 py-2 text-left transition ${
                          active
                            ? "border-[#D97757] bg-[#D97757]/12 text-[#141413] dark:bg-[#D97757]/20 dark:text-[#F4F3EE]"
                            : "border-[#E5E2D9] bg-white text-[#57564F] hover:border-[#D97757]/40 dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#B5B3AB]"
                        }`}
                      >
                        <div className="text-xs font-semibold">{q.title}</div>
                        <div className="mt-0.5 text-[10px] opacity-75">{q.sub}</div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-2.5">
                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Stage-1 Resolution
                  </span>
                  <select
                    value={`${stage1Height}x${stage1Width}`}
                    onChange={(e) => {
                      const found = LTX_RESOLUTION_OPTIONS.find((r) => r.value === e.target.value);
                      if (found) {
                        setStage1Height(found.h);
                        setStage1Width(found.w);
                      }
                    }}
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    {LTX_RESOLUTION_OPTIONS.map((r) => (
                      <option key={r.value} value={r.value}>
                        {r.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Frames @ 24 fps
                  </span>
                  <select
                    value={ltxFrames}
                    onChange={(e) => setLtxFrames(Number(e.target.value))}
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    {LTX_FRAME_OPTIONS.map((f) => (
                      <option key={f.frames} value={f.frames}>
                        {f.label}
                      </option>
                    ))}
                  </select>
                </label>

                <div className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Seed
                  </span>
                  <div className="flex gap-1">
                    <input
                      type="number"
                      value={seed}
                      onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))}
                      className="min-w-0 flex-1 rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                    />
                    <button
                      type="button"
                      title="Randomize seed"
                      onClick={() => setSeed(Math.floor(Math.random() * 1_000_000))}
                      className="inline-flex items-center justify-center rounded-lg border border-[#E5E2D9] bg-white px-2 text-[#57564F] transition hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#B5B3AB]"
                    >
                      <Dices className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                <label className="space-y-1">
                  <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                    Text Context
                  </span>
                  <select
                    value={textContextLen}
                    onChange={(e) => setTextContextLen(Number(e.target.value))}
                    className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    {CTX_OPTIONS.map((c) => (
                      <option key={c} value={c}>
                        {c} tokens
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <div className="mt-3 flex items-center justify-between rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-[11px] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <span className="font-medium text-[#6B6A64] dark:text-[#9E9C94]">Final Output</span>
                <span className="font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  {finalWidth}×{finalHeight} · {ltxFrames}f ({durationSecs}s) ·{" "}
                  {twoStage ? (fastStage2 ? "2-step S2" : "3-step S2") : "1-stage"} · ctx{" "}
                  {textContextLen}
                </span>
              </div>

              <div className="mt-3 space-y-2">
                <label className="flex cursor-pointer items-start justify-between gap-2 rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                  <div>
                    <div className="text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                      Two-Stage ×2 Spatial Upscale
                    </div>
                    <div className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                      Upscale Stage-1 latents ×2 and refine high-frequency detail
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={twoStage}
                    onChange={(e) => setTwoStage(e.target.checked)}
                    className="mt-0.5 accent-[#D97757]"
                  />
                </label>

                <label
                  className={`flex items-start justify-between gap-2 rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 dark:border-[#2E2E2B] dark:bg-[#1C1C1A] ${
                    twoStage ? "cursor-pointer" : "opacity-50"
                  }`}
                >
                  <div>
                    <div className="text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                      Fast 2-Step Stage-2 Refinement
                    </div>
                    <div className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                      Distilled 2-step sigma schedule (~33% faster Stage-2)
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    disabled={!twoStage}
                    checked={fastStage2}
                    onChange={(e) => setFastStage2(e.target.checked)}
                    className="mt-0.5 accent-[#D97757]"
                  />
                </label>

                <label className="flex cursor-pointer items-start justify-between gap-2 rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                  <div>
                    <div className="text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                      Synchronized 48 kHz Stereo Audio
                    </div>
                    <div className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                      Joint audio-video DiT generation muxed directly into MP4
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={enableAudio}
                    onChange={(e) => setEnableAudio(e.target.checked)}
                    className="mt-0.5 accent-[#D97757]"
                  />
                </label>
              </div>
            </>
          )}

          {error && (
            <div className="mt-3 rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-300">
              {error}
            </div>
          )}

          {/* Action Button */}
          <div className="mt-4 flex gap-2">
            <button
              type="button"
              disabled={isRunning || !canGenerate}
              onClick={() => void handleGenerate()}
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-[#D97757] px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#C66545] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isRunning ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {isRunning ? "Generating…" : firstFrameDataUrl ? "Generate I2V" : "Generate Video"}
            </button>
            {isRunning && (
              <button
                type="button"
                onClick={() => void handleCancel()}
                className="inline-flex items-center gap-1 rounded-xl border border-red-500/40 bg-red-500/10 px-3 py-2.5 text-xs font-semibold text-red-600 transition hover:bg-red-500/20 dark:text-red-300"
              >
                <XCircle className="h-4 w-4" />
                Cancel
              </button>
            )}
          </div>
        </aside>

        {/* Center Column: Cinema Stage */}
        <section className="relative flex min-h-[380px] min-w-0 flex-col bg-[#0B0D12] text-zinc-100">
          <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden p-4">
            {liveStreamUrl ? (
              <>
                <div className="absolute top-4 left-4 z-10 inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-zinc-950/85 px-3 py-1 font-mono text-[11px] text-emerald-300 backdrop-blur-md">
                  <Radio className="h-3.5 w-3.5 animate-pulse text-emerald-400" />
                  <span>LIVE fMP4 · {liveFramesEmitted}f streamed</span>
                </div>
                <video
                  key={liveStreamUrl}
                  src={liveStreamUrl}
                  controls
                  autoPlay
                  muted
                  playsInline
                  className="max-h-full max-w-full rounded-xl bg-black shadow-2xl"
                />
              </>
            ) : selectedEntry ? (
              <video
                key={selectedEntry.id}
                src={selectedEntry.url}
                controls
                autoPlay
                loop
                playsInline
                className="max-h-full max-w-full rounded-xl bg-black shadow-2xl"
              />
            ) : (
              <div className="flex flex-col items-center justify-center text-center text-zinc-500">
                <Film className="mb-3 h-12 w-12 opacity-30" />
                <div className="font-serif-editorial text-lg text-zinc-300">
                  {isMovieRollModel
                    ? "MovieRoll Rolling Cinema Stage"
                    : isWanModel
                      ? "Wan 2.2 Cinema Stage"
                      : "Tensa Cinema Stage"}
                </div>
                <p className="mt-1 max-w-md text-xs text-zinc-500">
                  Choose a video model, optionally upload a first frame for I2V, and press{" "}
                  <span className="font-mono text-zinc-300">⌘+Enter</span> to render native MP4 on{" "}
                  {status?.deviceName ?? "local GPU"}.
                </p>
              </div>
            )}

            {/* Frosted 3-Stage Pipeline Progress Overlay */}
            {isRunning && (
              <div className="absolute inset-x-6 bottom-6 mx-auto max-w-2xl rounded-2xl border border-white/15 bg-zinc-950/85 p-4 shadow-2xl backdrop-blur-md">
                <div className="mb-3 grid grid-cols-3 gap-2 text-[11px]">
                  {progressStages.map((st) => {
                    const done = activePhase > st.idx;
                    const active = activePhase === st.idx;
                    return (
                      <div
                        key={st.label}
                        className={`rounded-lg border px-2.5 py-1.5 text-center font-medium transition ${
                          done
                            ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                            : active
                              ? "border-[#D97757]/60 bg-[#D97757]/20 text-[#F4B49E]"
                              : "border-white/10 bg-white/5 text-zinc-500"
                        }`}
                      >
                        {st.label}
                      </div>
                    );
                  })}
                </div>

                <div className="h-2 w-full overflow-hidden rounded-full bg-white/10">
                  <div
                    className="shimmer-bar h-full rounded-full transition-all duration-300"
                    style={{ width: `${Math.max(4, progressPct)}%` }}
                  />
                </div>

                <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="truncate text-zinc-200">{progressMessage}</span>
                  <span className="font-mono text-[11px] text-zinc-400">
                    {progressPct}%
                    {elapsedSecs ? ` · ${elapsedSecs}s` : ""}
                    {gpuMib ? ` · GPU ${gpuMib} GiB` : ""}
                  </span>
                </div>
              </div>
            )}
          </div>

          {/* Bottom Video Meta Bar */}
          {selectedEntry && (
            <div className="shrink-0 border-t border-white/10 bg-zinc-950/95 px-4 py-3">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0 flex-1 space-y-1.5">
                  <p className="line-clamp-2 text-xs leading-relaxed text-zinc-200">
                    {selectedMeta.prompt ?? selectedEntry.title}
                  </p>
                  <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-zinc-400">
                    <span className="rounded bg-[#D97757]/20 px-2 py-0.5 text-[#F4B49E]">
                      {selectedEntry.modelId}
                    </span>
                    {selectedMeta.width && selectedMeta.height && (
                      <span className="rounded bg-white/8 px-2 py-0.5 text-zinc-200">
                        {selectedMeta.width}×{selectedMeta.height}
                      </span>
                    )}
                    {selectedMeta.numFrames && (
                      <span className="rounded bg-white/8 px-2 py-0.5">
                        {selectedMeta.numFrames}f @ {selectedMeta.frameRate ?? 24}fps
                      </span>
                    )}
                    {selectedMeta.steps !== undefined && (
                      <span className="rounded bg-white/8 px-2 py-0.5">
                        {selectedMeta.steps} steps
                      </span>
                    )}
                    {selectedMeta.hasFirstFrame && (
                      <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-emerald-300">
                        I2V
                      </span>
                    )}
                    {selectedMeta.seed !== undefined && (
                      <span className="rounded bg-white/8 px-2 py-0.5">
                        seed {selectedMeta.seed}
                      </span>
                    )}
                    {selectedMeta.generationSecs !== undefined && (
                      <span className="rounded bg-white/8 px-2 py-0.5">
                        {selectedMeta.generationSecs.toFixed(1)}s
                      </span>
                    )}
                    {selectedMeta.eventsCount !== undefined && selectedMeta.eventsCount > 1 && (
                      <span className="rounded bg-sky-500/20 px-2 py-0.5 text-sky-300">
                        {selectedMeta.eventsCount} events
                      </span>
                    )}
                    {selectedMeta.chunksEmitted !== undefined && (
                      <span className="rounded bg-white/8 px-2 py-0.5">
                        {selectedMeta.chunksEmitted} chunks
                      </span>
                    )}
                    {selectedMeta.kvRecomputeCount !== undefined &&
                      selectedMeta.kvRecomputeCount > 0 && (
                        <span className="rounded bg-white/8 px-2 py-0.5">
                          KV recomp ×{selectedMeta.kvRecomputeCount}
                        </span>
                      )}
                    {selectedMeta.streamPlayback && (
                      <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-emerald-300">
                        fMP4
                      </span>
                    )}
                    {selectedMeta.modelFamily !== "wan" &&
                      selectedMeta.modelFamily !== "movieroll" && (
                        <span className="inline-flex items-center gap-1 rounded bg-white/8 px-2 py-0.5">
                          {selectedMeta.enableAudio !== false ? (
                            <>
                              <Volume2 className="h-3 w-3 text-emerald-400" />
                              48kHz Stereo
                            </>
                          ) : (
                            <>
                              <VolumeX className="h-3 w-3 text-zinc-500" />
                              Silent
                            </>
                          )}
                        </span>
                      )}
                    {selectedMeta.metal4Nax && (
                      <span className="rounded bg-[#D97757]/20 px-2 py-0.5 text-[#F4B49E]">
                        Metal 4 NAX
                      </span>
                    )}
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleReuseSeed(selectedEntry)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-white/10"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Reuse Seed
                  </button>
                  <a
                    href={selectedEntry.url}
                    download={`${
                      selectedMeta.modelFamily === "movieroll"
                        ? "movieroll"
                        : selectedMeta.modelFamily === "wan"
                          ? "wan"
                          : "ltx"
                    }-${selectedEntry.id.slice(0, 8)}.mp4`}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#D97757] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[#C66545]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download MP4
                  </a>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Right Column: Gallery History */}
        <aside className="flex min-h-0 flex-col overflow-hidden border-t border-[#E5E2D9] bg-[#F5F3EC]/70 lg:border-t-0 lg:border-l dark:border-[#2A2A27] dark:bg-[#181816]">
          <div className="flex items-center justify-between border-b border-[#E5E2D9] px-3.5 py-2.5 dark:border-[#2A2A27]">
            <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Gallery ({history.length})
            </span>
            <button
              type="button"
              onClick={() => void refreshHistory()}
              className="rounded-lg p-1 text-[#6B6A64] transition hover:bg-black/5 dark:hover:bg-white/10"
              title="Refresh gallery"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex-1 space-y-2 overflow-y-auto p-3">
            {history.length === 0 ? (
              <div className="rounded-xl border border-dashed border-[#DFDCD2] p-5 text-center text-xs text-[#8C8A82] dark:border-[#2E2E2B]">
                Generated videos will appear here.
              </div>
            ) : (
              history.map((item) => {
                const meta = parseVideoMeta(item.metadata);
                const active = selectedEntry?.id === item.id;
                return (
                  <div
                    key={item.id}
                    className={`group rounded-xl border p-2.5 transition ${
                      active
                        ? "border-[#D97757] bg-[#D97757]/10 dark:bg-[#D97757]/15"
                        : "border-[#E5E2D9] bg-white hover:border-[#D97757]/40 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => setSelectedEntry(item)}
                        className="flex min-w-0 flex-1 flex-col text-left"
                      >
                        <div className="flex items-center gap-1.5 font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                          <Play className="h-2.5 w-2.5 text-[#D97757]" />
                          <span>
                            {meta.width && meta.height
                              ? `${meta.width}×${meta.height}`
                              : "MP4"}
                          </span>
                          {meta.numFrames && <span>· {meta.numFrames}f</span>}
                          {meta.generationSecs && (
                            <span>· {meta.generationSecs.toFixed(1)}s</span>
                          )}
                        </div>
                        <p className="mt-1 line-clamp-2 text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                          {meta.prompt ?? item.title}
                        </p>
                        <div className="mt-1.5 flex items-center gap-2 font-mono text-[10px] text-[#8C8A82]">
                          <span>{item.modelId}</span>
                          {meta.hasFirstFrame && <span>· I2V</span>}
                          <span>{formatTimeAgo(item.createdAtUnixS)}</span>
                        </div>
                      </button>

                      <button
                        type="button"
                        title="Delete video"
                        onClick={() => void handleDeleteEntry(item.id)}
                        className="rounded p-1 text-[#8C8A82] opacity-0 transition hover:bg-red-500/15 hover:text-red-500 group-hover:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
