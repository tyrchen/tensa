import {
  AlertCircle,
  Check,
  Columns2,
  Copy,
  Dices,
  Download,
  Image as ImageIcon,
  Layers,
  Loader2,
  Maximize2,
  Plus,
  RotateCcw,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchAllModels, generateImages, type ImageLoraSpec } from "../api";
import { copyTextToClipboard } from "../clipboard";
import type { ModelSnapshot } from "../runtimeApi";
import type { ModelAliasInfo } from "../types";

interface ImagePageProps {
  models: ModelSnapshot[];
  onModelActivity: () => void;
}

interface ResolutionPreset {
  size: string;
  label: string;
  aspect: string;
}

interface ImageModelOption {
  id: string;
  label: string;
  engine: "z-image-turbo" | "flux-schnell";
  state?: ModelSnapshot["state"];
  registered: boolean;
}

interface LoraDraft {
  id: string;
  path: string;
  scale: number;
}

export interface GalleryItem {
  id: string;
  dataUrl: string;
  prompt: string;
  negativePrompt?: string;
  model: string;
  engine: string;
  size: string;
  steps: number;
  guidanceScale: number;
  seed: number;
  latencyMs: number;
  activeLoras: string[];
  createdAt: number;
}

const RESOLUTION_PRESETS: ResolutionPreset[] = [
  { size: "512x512", label: "512×512", aspect: "1:1 Fast" },
  { size: "768x768", label: "768×768", aspect: "1:1 Balanced" },
  { size: "1024x1024", label: "1024×1024", aspect: "1:1 HD" },
  { size: "1024x576", label: "1024×576", aspect: "16:9 Wide" },
  { size: "576x1024", label: "576×1024", aspect: "9:16 Tall" },
];

const PROMPT_PRESETS: Array<{ label: string; prompt: string; negative?: string }> = [
  {
    label: "Kyoto Courtyard",
    prompt:
      "Serene Kyoto cedar courtyard in soft morning mist, raked gravel garden, mossy stone lantern, warm architectural sunlight, shot on medium format film.",
    negative: "oversaturated, blurry, watermark, low contrast",
  },
  {
    label: "Ceramic Still Life",
    prompt:
      "Editorial studio photograph of hand-thrown celadon ceramic vessels on warm travertine stone, crisp raking north window light, subtle shadows, minimal composition.",
    negative: "plastic, cluttered background, harsh flash",
  },
  {
    label: "Cybernetic Watch",
    prompt:
      "Macro industrial design render of a brushed titanium skeleton wristwatch with sapphire gears and warm copper accents resting on dark slate, precision studio lighting.",
    negative: "noisy, deformed hands, text artifacts",
  },
  {
    label: "Alpine Observatory",
    prompt:
      "Minimalist concrete astronomical observatory perched on a snowy granite ridge at blue hour, glowing amber interior windows, crisp Milky Way overhead.",
    negative: "hazy, cartoon, low resolution",
  },
];

const DEFAULT_MODEL_PRESETS: Array<{ id: string; label: string; engine: "z-image-turbo" | "flux-schnell" }> = [
  { id: "Tongyi-MAI/Z-Image-Turbo", label: "Z-Image-Turbo (6B S3-DiT)", engine: "z-image-turbo" },
  { id: "flux-schnell", label: "FLUX.1-schnell (+ LoRA)", engine: "flux-schnell" },
];

export function detectImageEngine(modelId: string, family?: string): "z-image-turbo" | "flux-schnell" {
  const probe = `${modelId} ${family ?? ""}`.toLowerCase();
  if (probe.includes("z-image") || probe.includes("z_image") || probe.includes("zimage")) {
    return "z-image-turbo";
  }
  return "flux-schnell";
}

function isImageAlias(m: ModelAliasInfo): boolean {
  const caps = m.tensa?.descriptor?.capabilities;
  if (Array.isArray(caps) && caps.includes("image")) return true;
  const family = (m.tensa?.descriptor?.family ?? "").toLowerCase();
  const id = m.id.toLowerCase();
  return (
    family.includes("flux") ||
    family.includes("z-image") ||
    id.includes("flux") ||
    id.includes("z-image") ||
    id.includes("z_image")
  );
}

function randomSeed(): number {
  return Math.floor(Math.random() * 2_147_483_647) + 1;
}

function formatLatency(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

export function ImagePage({ models, onModelActivity }: ImagePageProps) {
  const [apiModels, setApiModels] = useState<ModelAliasInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [prompt, setPrompt] = useState<string>(PROMPT_PRESETS[0].prompt);
  const [negativePrompt, setNegativePrompt] = useState<string>("");
  const [size, setSize] = useState<string>("1024x1024");
  const [steps, setSteps] = useState<number>(8);
  const [guidanceScale, setGuidanceScale] = useState<number>(0.0);
  const [batchCount, setBatchCount] = useState<number>(1);
  const [seed, setSeed] = useState<number>(42);
  const [autoRandomSeed, setAutoRandomSeed] = useState<boolean>(false);
  const [loras, setLoras] = useState<LoraDraft[]>([]);

  const [generating, setGenerating] = useState<boolean>(false);
  const [elapsedMs, setElapsedMs] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [gallery, setGallery] = useState<GalleryItem[]>([]);
  const [zoomedItem, setZoomedItem] = useState<GalleryItem | null>(null);
  const [compareMode, setCompareMode] = useState<boolean>(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let active = true;
    void fetchAllModels().then((all) => {
      if (active) setApiModels(all.filter(isImageAlias));
    });
    return () => {
      active = false;
      abortRef.current?.abort();
    };
  }, []);

  const modelOptions = useMemo<ImageModelOption[]>(() => {
    const map = new Map<string, ImageModelOption>();
    for (const snap of models) {
      if (!snap.descriptor.capabilities.includes("image")) continue;
      const engine = detectImageEngine(snap.descriptor.id, snap.descriptor.family);
      map.set(snap.descriptor.id, {
        id: snap.descriptor.id,
        label: snap.descriptor.id,
        engine,
        state: snap.state,
        registered: true,
      });
    }
    for (const alias of apiModels) {
      if (map.has(alias.id)) continue;
      const engine = detectImageEngine(alias.id, alias.tensa?.descriptor?.family);
      map.set(alias.id, {
        id: alias.id,
        label: alias.id,
        engine,
        registered: true,
      });
    }
    for (const preset of DEFAULT_MODEL_PRESETS) {
      const hasSameEngine = Array.from(map.values()).some((m) => m.engine === preset.engine);
      if (!map.has(preset.id) && !hasSameEngine) {
        map.set(preset.id, {
          id: preset.id,
          label: preset.label,
          engine: preset.engine,
          registered: false,
        });
      }
    }
    return Array.from(map.values());
  }, [models, apiModels]);

  useEffect(() => {
    if (!selectedModel && modelOptions.length > 0) {
      const initial = modelOptions[0];
      setSelectedModel(initial.id);
      setSteps(initial.engine === "z-image-turbo" ? 8 : 4);
      setGuidanceScale(0.0);
    }
  }, [modelOptions, selectedModel]);

  const activeModelOption = useMemo(
    () =>
      modelOptions.find((m) => m.id === selectedModel) ??
      modelOptions[0] ?? {
        id: "Tongyi-MAI/Z-Image-Turbo",
        label: "Z-Image-Turbo (6B S3-DiT)",
        engine: "z-image-turbo" as const,
        registered: false,
      },
    [modelOptions, selectedModel],
  );

  const isZImage = activeModelOption.engine === "z-image-turbo";

  const handleModelChange = useCallback(
    (nextId: string) => {
      setSelectedModel(nextId);
      const opt = modelOptions.find((m) => m.id === nextId);
      const engine = opt?.engine ?? detectImageEngine(nextId);
      setSteps(engine === "z-image-turbo" ? 8 : 4);
      if (engine === "flux-schnell") {
        setGuidanceScale(0.0);
      }
    },
    [modelOptions],
  );

  useEffect(() => {
    if (!generating) return;
    const start = Date.now();
    setElapsedMs(0);
    const id = window.setInterval(() => setElapsedMs(Date.now() - start), 100);
    return () => window.clearInterval(id);
  }, [generating]);

  const handleAddLora = () => {
    setLoras((prev) => [
      ...prev,
      { id: `lora-${Date.now()}-${prev.length}`, path: "", scale: 0.8 },
    ]);
  };

  const handleUpdateLora = (id: string, patch: Partial<LoraDraft>) => {
    setLoras((prev) => prev.map((l) => (l.id === id ? { ...l, ...patch } : l)));
  };

  const handleRemoveLora = (id: string) => {
    setLoras((prev) => prev.filter((l) => l.id !== id));
  };

  const handleGenerate = useCallback(async () => {
    const trimmedPrompt = prompt.trim();
    if (!trimmedPrompt) {
      setError("Please enter a prompt before generating.");
      return;
    }

    const activeSeed = autoRandomSeed ? randomSeed() : seed;
    if (autoRandomSeed) {
      setSeed(activeSeed);
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setGenerating(true);
    setError(null);
    const startedAt = performance.now();

    try {
      const validLoras: ImageLoraSpec[] = !isZImage
        ? loras
            .map((l) => ({ path: l.path.trim(), scale: l.scale }))
            .filter((l) => l.path.length > 0)
        : [];

      const resp = await generateImages(
        {
          model: activeModelOption.id,
          prompt: trimmedPrompt,
          ...(negativePrompt.trim() ? { negative_prompt: negativePrompt.trim() } : {}),
          size,
          n: batchCount,
          steps,
          ...(isZImage ? { guidance_scale: guidanceScale } : {}),
          seed: activeSeed,
          ...(validLoras.length > 0 ? { loras: validLoras } : {}),
          response_format: "b64_json",
        },
        "",
        controller.signal,
      );

      const latencyMs = Math.max(1, performance.now() - startedAt);
      const now = Date.now();
      const newItems: GalleryItem[] = (resp.data ?? []).map((entry, idx) => ({
        id: `img-${now}-${idx}-${Math.random().toString(36).slice(2, 7)}`,
        dataUrl: `data:image/png;base64,${entry.b64_json}`,
        prompt: trimmedPrompt,
        negativePrompt: negativePrompt.trim() || undefined,
        model: resp.model || activeModelOption.id,
        engine: resp.engine || activeModelOption.engine,
        size,
        steps,
        guidanceScale: isZImage ? guidanceScale : 0,
        seed: entry.seed ?? activeSeed + idx,
        latencyMs,
        activeLoras: Array.isArray(resp.activeLoras)
          ? resp.activeLoras
          : typeof resp.activeLoras === "number" && resp.activeLoras > 0
            ? validLoras.map((l) => `${l.path} (${l.scale.toFixed(2)})`)
            : [],
        createdAt: now,
      }));

      if (newItems.length === 0) {
        setError("Server returned an empty image payload.");
      } else {
        setGallery((prev) => [...newItems, ...prev]);
        onModelActivity();
      }
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setGenerating(false);
    }
  }, [
    prompt,
    negativePrompt,
    size,
    batchCount,
    steps,
    guidanceScale,
    seed,
    autoRandomSeed,
    loras,
    isZImage,
    activeModelOption,
    onModelActivity,
  ]);

  const toggleCompareItem = (id: string) => {
    setCompareIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 2) return [prev[1], id];
      return [...prev, id];
    });
  };

  const compareItems = useMemo(
    () =>
      compareIds
        .map((id) => gallery.find((item) => item.id === id))
        .filter((x): x is GalleryItem => Boolean(x)),
    [compareIds, gallery],
  );

  const latestItem = gallery[0] ?? null;

  const handleReuseSettings = (item: GalleryItem) => {
    setPrompt(item.prompt);
    setNegativePrompt(item.negativePrompt ?? "");
    setSize(item.size);
    setSteps(item.steps);
    setGuidanceScale(item.guidanceScale);
    setSeed(item.seed);
    setAutoRandomSeed(false);
    if (modelOptions.some((m) => m.id === item.model)) {
      setSelectedModel(item.model);
    }
  };

  const handleCopyPrompt = async (item: GalleryItem) => {
    await copyTextToClipboard(item.prompt);
    setCopiedId(item.id);
    window.setTimeout(() => setCopiedId((cur) => (cur === item.id ? null : cur)), 1500);
  };

  const handleDeleteItem = (id: string) => {
    setGallery((prev) => prev.filter((item) => item.id !== id));
    setCompareIds((prev) => prev.filter((x) => x !== id));
    setZoomedItem((cur) => (cur?.id === id ? null : cur));
  };

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 flex-col overflow-hidden bg-[#FAF9F5] text-[#141413] lg:flex-row dark:bg-[#141413] dark:text-[#F4F3EE]">
      {/* Left Configuration Sidebar */}
      <aside className="flex w-full shrink-0 flex-col border-b border-[#E5E2D9] bg-[#F2EFE7]/75 lg:w-[390px] lg:border-r lg:border-b-0 dark:border-[#2A2A27] dark:bg-[#181816]">
        <div className="flex items-center justify-between border-b border-[#E5E2D9] px-4 py-3 dark:border-[#2A2A27]">
          <div className="flex items-center gap-2">
            <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#D97757]/15 text-[#C66545] dark:text-[#E89174]">
              <ImageIcon className="h-4 w-4" />
            </span>
            <div>
              <h1 className="text-sm font-semibold leading-tight">Image Studio</h1>
              <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Z-Image-Turbo 6B S3-DiT &amp; FLUX.1-schnell
              </p>
            </div>
          </div>
          <span className="rounded-full border border-[#E5E2D9] bg-white px-2 py-0.5 font-mono text-[10px] font-medium text-[#57564F] dark:border-[#2E2E2B] dark:bg-[#222220] dark:text-[#A3A199]">
            {isZImage ? "S3-DiT" : "FLUX"}
          </span>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          {/* Model Selector */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <label
                htmlFor="image-model-select"
                className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]"
              >
                Image Model
              </label>
              <span className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                {activeModelOption.registered
                  ? activeModelOption.state === "ready"
                    ? "Resident"
                    : "On-demand"
                  : "Preset"}
              </span>
            </div>
            <select
              id="image-model-select"
              aria-label="Image Model"
              value={activeModelOption.id}
              onChange={(e) => handleModelChange(e.target.value)}
              className="w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-xs font-medium outline-none transition focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
            >
              {modelOptions.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                  {opt.registered ? "" : " (preset)"}
                </option>
              ))}
            </select>
          </div>

          {/* Prompt */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <label
                htmlFor="image-prompt-input"
                className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]"
              >
                Prompt
              </label>
              <span className="font-mono text-[10px] text-[#8C897F]">{prompt.length} chars</span>
            </div>
            <textarea
              id="image-prompt-input"
              rows={4}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !generating) {
                  void handleGenerate();
                }
              }}
              placeholder="Describe the scene, lighting, lens, materials..."
              className="w-full resize-none rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-xs leading-relaxed outline-none transition focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
            />
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {PROMPT_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => {
                    setPrompt(preset.prompt);
                    if (isZImage && preset.negative) setNegativePrompt(preset.negative);
                  }}
                  className="rounded-lg border border-[#E5E2D9] bg-white/80 px-2 py-0.5 text-[10px] font-medium text-[#57564F] transition hover:border-[#D97757]/60 hover:text-[#141413] dark:border-[#2E2E2B] dark:bg-[#222220] dark:text-[#A3A199] dark:hover:text-[#F4F3EE]"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          {/* Optional Negative Prompt */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <label
                htmlFor="image-negative-prompt-input"
                className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]"
              >
                Negative Prompt
                <span className="ml-1 font-normal text-[#8C897F]">(optional)</span>
              </label>
              {isZImage && guidanceScale <= 1.0 && negativePrompt.trim() && (
                <span className="text-[10px] text-amber-600 dark:text-amber-400">
                  Set guidance &gt; 1.0 for CFG
                </span>
              )}
            </div>
            <textarea
              id="image-negative-prompt-input"
              rows={2}
              value={negativePrompt}
              onChange={(e) => setNegativePrompt(e.target.value)}
              placeholder="Things to avoid (used with Z-Image CFG guidance > 1.0)..."
              className="w-full resize-none rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-xs leading-relaxed outline-none transition focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
            />
          </div>

          {/* Resolution / Aspect Ratio Presets */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-xs font-semibold">Resolution</span>
              <span className="font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                {size}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 lg:grid-cols-2">
              {RESOLUTION_PRESETS.map((preset) => {
                const active = size === preset.size;
                return (
                  <button
                    key={preset.size}
                    type="button"
                    onClick={() => setSize(preset.size)}
                    className={`flex items-center justify-between rounded-xl border px-2.5 py-1.5 text-left text-xs transition ${
                      active
                        ? "border-[#D97757] bg-[#D97757]/12 font-semibold text-[#C66545] dark:bg-[#D97757]/20 dark:text-[#E89174]"
                        : "border-[#E5E2D9] bg-white text-[#57564F] hover:border-[#D97757]/40 dark:border-[#2E2E2B] dark:bg-[#1E1E1C] dark:text-[#A3A199]"
                    }`}
                  >
                    <span className="font-mono text-[11px]">{preset.label}</span>
                    <span className="text-[10px] opacity-75">{preset.aspect}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Steps & Guidance Sliders */}
          <div className="grid grid-cols-1 gap-3 rounded-xl border border-[#E5E2D9] bg-white/75 p-3 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor="image-steps-slider" className="font-medium">
                  Denoising Steps
                </label>
                <span className="font-mono text-[11px] font-semibold text-[#C66545] dark:text-[#E89174]">
                  {steps} {isZImage ? "(Turbo: 8)" : "(schnell: 4)"}
                </span>
              </div>
              <input
                id="image-steps-slider"
                aria-label="Denoising Steps"
                type="range"
                min={1}
                max={isZImage ? 50 : 30}
                step={1}
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
                className="w-full accent-[#D97757]"
              />
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor="image-guidance-slider" className="font-medium">
                  Guidance Scale
                </label>
                <span className="font-mono text-[11px] font-semibold">
                  {guidanceScale.toFixed(1)}
                  {isZImage && guidanceScale <= 1.0 ? " (Turbo)" : ""}
                </span>
              </div>
              <input
                id="image-guidance-slider"
                aria-label="Guidance Scale"
                type="range"
                min={0}
                max={12}
                step={0.5}
                value={guidanceScale}
                disabled={!isZImage}
                onChange={(e) => setGuidanceScale(Number(e.target.value))}
                className="w-full accent-[#D97757] disabled:opacity-40"
              />
              <p className="mt-0.5 text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                {isZImage
                  ? "0.0 runs fast single-pass Turbo; > 1.0 enables two-pass CFG."
                  : "FLUX.1-schnell is timestep-distilled (guidance fixed internally)."}
              </p>
            </div>

            <div className="grid grid-cols-2 gap-2.5 pt-1">
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor="image-seed-input" className="font-medium">
                    Seed
                  </label>
                  <button
                    type="button"
                    onClick={() => setSeed(randomSeed())}
                    title="Randomize seed"
                    className="inline-flex items-center gap-0.5 text-[10px] font-medium text-[#C66545] hover:underline dark:text-[#E89174]"
                  >
                    <Dices className="h-3 w-3" />
                    Roll
                  </button>
                </div>
                <input
                  id="image-seed-input"
                  aria-label="Seed"
                  type="number"
                  min={0}
                  value={seed}
                  onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))}
                  className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                />
                <label className="mt-1 flex cursor-pointer items-center gap-1.5 text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                  <input
                    type="checkbox"
                    checked={autoRandomSeed}
                    onChange={(e) => setAutoRandomSeed(e.target.checked)}
                    className="accent-[#D97757]"
                  />
                  Auto-randomize each run
                </label>
              </div>

              <div>
                <div className="mb-1 text-xs font-medium">Images (n)</div>
                <div className="grid grid-cols-4 gap-1">
                  {[1, 2, 3, 4].map((count) => (
                    <button
                      key={count}
                      type="button"
                      onClick={() => setBatchCount(count)}
                      className={`rounded-lg border py-1.5 font-mono text-xs font-semibold transition ${
                        batchCount === count
                          ? "border-[#D97757] bg-[#D97757]/15 text-[#C66545] dark:text-[#E89174]"
                          : "border-[#E5E2D9] bg-[#FAF9F5] text-[#57564F] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#A3A199]"
                      }`}
                    >
                      {count}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* FLUX Runtime LoRA Section */}
          <div className="rounded-xl border border-[#E5E2D9] bg-white/75 p-3 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
            <div className="mb-2 flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-xs font-semibold">
                <Layers className="h-3.5 w-3.5 text-[#D97757]" />
                <span>Runtime LoRA Adapters</span>
              </div>
              {!isZImage && (
                <button
                  type="button"
                  onClick={handleAddLora}
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-0.5 text-[10px] font-medium hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                >
                  <Plus className="h-3 w-3" />
                  Add LoRA
                </button>
              )}
            </div>

            {isZImage ? (
              <p className="text-[11px] leading-relaxed text-[#6B6A64] dark:text-[#9E9C94]">
                Runtime `.safetensors` LoRA merging is active for FLUX.1-schnell models. Switch to
                FLUX.1-schnell above to attach style or character LoRAs.
              </p>
            ) : loras.length === 0 ? (
              <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Optional: attach one or more local `.safetensors` LoRA paths fused per-request.
              </p>
            ) : (
              <div className="space-y-2">
                {loras.map((lora, idx) => (
                  <div
                    key={lora.id}
                    className="space-y-1.5 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] p-2 dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    <div className="flex items-center gap-1.5">
                      <input
                        aria-label={`LoRA Path ${idx + 1}`}
                        type="text"
                        value={lora.path}
                        onChange={(e) => handleUpdateLora(lora.id, { path: e.target.value })}
                        placeholder="/path/to/style-lora.safetensors"
                        className="min-w-0 flex-1 rounded-md border border-[#E5E2D9] bg-white px-2 py-1 font-mono text-[11px] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                      />
                      <button
                        type="button"
                        onClick={() => handleRemoveLora(lora.id)}
                        title="Remove LoRA"
                        className="rounded p-1 text-[#6B6A64] hover:bg-red-500/10 hover:text-red-500"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">Scale</span>
                      <input
                        aria-label={`LoRA Scale ${idx + 1}`}
                        type="range"
                        min={0}
                        max={2}
                        step={0.05}
                        value={lora.scale}
                        onChange={(e) =>
                          handleUpdateLora(lora.id, { scale: Number(e.target.value) })
                        }
                        className="flex-1 accent-[#D97757]"
                      />
                      <span className="w-9 text-right font-mono text-[10px]">
                        {lora.scale.toFixed(2)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {error && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-xl border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span className="break-words">{error}</span>
            </div>
          )}
        </div>

        {/* Sticky Generate Action Footer */}
        <div className="border-t border-[#E5E2D9] bg-[#F2EFE7] p-3.5 dark:border-[#2A2A27] dark:bg-[#181816]">
          <button
            type="button"
            disabled={generating || !prompt.trim()}
            onClick={() => void handleGenerate()}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#D97757] px-4 py-2.5 text-xs font-semibold text-white shadow-xs transition hover:bg-[#C66545] disabled:cursor-not-allowed disabled:opacity-50"
          >
            {generating ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Generating ({formatLatency(elapsedMs)})…</span>
              </>
            ) : (
              <>
                <Sparkles className="h-4 w-4" />
                <span>
                  Generate {batchCount > 1 ? `${batchCount} Images` : "Image"}
                </span>
              </>
            )}
          </button>
        </div>
      </aside>

      {/* Right Full-Width Gallery & Side-by-Side Workspace */}
      <section className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
        {/* Telemetry & Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E5E2D9] bg-[#FAF9F5] px-5 py-2.5 dark:border-[#2A2A27] dark:bg-[#161614]">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Gallery ({gallery.length})
            </span>
            {latestItem && (
              <>
                <span className="h-3.5 w-px bg-[#E5E2D9] dark:bg-[#2E2E2B]" />
                <span className="rounded-md bg-[#F2EFE7] px-2 py-0.5 font-mono text-[11px] text-[#57564F] dark:bg-[#222220] dark:text-[#A3A199]">
                  {latestItem.model}
                </span>
                <span className="rounded-md bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-700 dark:text-emerald-300">
                  {formatLatency(latestItem.latencyMs)}
                </span>
                <span className="font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  {latestItem.size} · {latestItem.steps} steps · seed {latestItem.seed}
                </span>
              </>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={gallery.length < 2}
              onClick={() => {
                setCompareMode((prev) => {
                  const next = !prev;
                  if (next && compareIds.length < 2 && gallery.length >= 2) {
                    setCompareIds([gallery[0].id, gallery[1].id]);
                  }
                  return next;
                });
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition disabled:opacity-40 ${
                compareMode
                  ? "border-[#D97757] bg-[#D97757]/15 text-[#C66545] dark:text-[#E89174]"
                  : "border-[#E5E2D9] bg-white text-[#57564F] hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#1E1E1C] dark:text-[#A3A199]"
              }`}
            >
              <Columns2 className="h-3.5 w-3.5" />
              <span>Side-by-Side Compare</span>
            </button>
          </div>
        </div>

        {/* Main Scrollable Content */}
        <div className="min-h-0 flex-1 overflow-y-auto p-5">
          {/* Side-by-Side Comparison Stage */}
          {compareMode && compareItems.length === 2 && (
            <div className="mb-6 rounded-2xl border border-[#D97757]/40 bg-[#F2EFE7]/70 p-4 dark:bg-[#1B1B19]">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2 text-xs font-semibold">
                  <Columns2 className="h-4 w-4 text-[#D97757]" />
                  <span>Side-by-Side Comparison</span>
                </div>
                <button
                  type="button"
                  onClick={() => setCompareMode(false)}
                  className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-[#6B6A64] hover:bg-black/5 dark:text-[#9E9C94] dark:hover:bg-white/10"
                >
                  <X className="h-3.5 w-3.5" />
                  Close Compare
                </button>
              </div>
              <div className="grid w-full grid-cols-1 gap-4 md:grid-cols-2">
                {compareItems.map((item, idx) => (
                  <div
                    key={item.id}
                    className="overflow-hidden rounded-xl border border-[#E5E2D9] bg-white dark:border-[#2A2A27] dark:bg-[#141413]"
                  >
                    <div className="flex items-center justify-between border-b border-[#E5E2D9] px-3 py-2 text-[11px] dark:border-[#2A2A27]">
                      <span className="font-semibold">
                        {idx === 0 ? "A" : "B"} · {item.model}
                      </span>
                      <span className="font-mono text-[#6B6A64] dark:text-[#9E9C94]">
                        {item.size} · {item.steps}s · seed {item.seed} ·{" "}
                        {formatLatency(item.latencyMs)}
                      </span>
                    </div>
                    <img
                      src={item.dataUrl}
                      alt={item.prompt}
                      onClick={() => setZoomedItem(item)}
                      className="max-h-[460px] w-full cursor-zoom-in object-contain bg-[#F6F4ED] dark:bg-[#10100F]"
                    />
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Empty State or Full-Width Gallery Grid */}
          {gallery.length === 0 ? (
            <div className="flex h-full min-h-[360px] w-full flex-col items-center justify-center rounded-2xl border border-dashed border-[#DDD9CE] bg-white/50 p-8 text-center dark:border-[#2A2A27] dark:bg-[#181816]/60">
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-[#D97757]/12 text-[#D97757]">
                <ImageIcon className="h-6 w-6" />
              </div>
              <h2 className="text-base font-semibold">Generate native GPU images</h2>
              <p className="mt-1.5 text-xs leading-relaxed text-[#6B6A64] dark:text-[#9E9C94]">
                Run Tongyi-MAI/Z-Image-Turbo (6B S3-DiT) or FLUX.1-schnell with runtime LoRAs via{" "}
                <code className="rounded bg-black/5 px-1 py-0.5 font-mono dark:bg-white/10">
                  POST /v1/images/generations
                </code>
                .
              </p>
              <div className="mt-5 grid w-full grid-cols-1 gap-3 text-left sm:grid-cols-2">
                <div className="rounded-xl border border-[#E5E2D9] bg-white p-3.5 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                  <div className="text-xs font-semibold text-[#C66545] dark:text-[#E89174]">
                    Z-Image-Turbo (6B S3-DiT)
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-[#6B6A64] dark:text-[#9E9C94]">
                    8-step single-stream diffusion transformer with BF16, Block-FP8, and GGUF
                    weights, plus optional two-pass Classifier-Free Guidance.
                  </p>
                </div>
                <div className="rounded-xl border border-[#E5E2D9] bg-white p-3.5 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                  <div className="text-xs font-semibold text-[#C66545] dark:text-[#E89174]">
                    FLUX.1-schnell + Runtime LoRA
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-[#6B6A64] dark:text-[#9E9C94]">
                    4-step rectified flow synthesis with per-request `.safetensors` LoRA merging and
                    deterministic seed control.
                  </p>
                </div>
              </div>
            </div>
          ) : (
            <div className="grid w-full grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
              {gallery.map((item) => {
                const isCompared = compareIds.includes(item.id);
                return (
                  <article
                    key={item.id}
                    className={`group flex flex-col overflow-hidden rounded-2xl border bg-white shadow-2xs transition dark:bg-[#1C1C1A] ${
                      isCompared
                        ? "border-[#D97757] ring-1 ring-[#D97757]/50"
                        : "border-[#E5E2D9] dark:border-[#2A2A27]"
                    }`}
                  >
                    <div className="relative aspect-square w-full overflow-hidden bg-[#F2EFE7] dark:bg-[#121210]">
                      <img
                        src={item.dataUrl}
                        alt={item.prompt}
                        onClick={() => setZoomedItem(item)}
                        className="h-full w-full cursor-zoom-in object-cover transition duration-300 group-hover:scale-[1.015]"
                      />
                      <div className="absolute top-2 left-2 flex items-center gap-1">
                        <span className="rounded-full bg-black/65 px-2 py-0.5 font-mono text-[10px] font-medium text-white backdrop-blur-xs">
                          {item.engine}
                        </span>
                        <span className="rounded-full bg-black/65 px-2 py-0.5 font-mono text-[10px] text-white/90 backdrop-blur-xs">
                          {formatLatency(item.latencyMs)}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => setZoomedItem(item)}
                        title="Inspect full size"
                        className="absolute top-2 right-2 rounded-lg bg-black/60 p-1.5 text-white opacity-0 backdrop-blur-xs transition group-hover:opacity-100 hover:bg-black/80"
                      >
                        <Maximize2 className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    <div className="flex flex-1 flex-col justify-between gap-2.5 p-3">
                      <div>
                        <p className="line-clamp-2 text-xs leading-relaxed text-[#141413] dark:text-[#F4F3EE]">
                          {item.prompt}
                        </p>
                        <div className="mt-1.5 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                          <span>{item.size}</span>
                          <span>·</span>
                          <span>{item.steps} steps</span>
                          <span>·</span>
                          <span>seed {item.seed}</span>
                          {item.guidanceScale > 0 && (
                            <>
                              <span>·</span>
                              <span>CFG {item.guidanceScale.toFixed(1)}</span>
                            </>
                          )}
                        </div>
                        {item.activeLoras.length > 0 && (
                          <div className="mt-1 truncate font-mono text-[10px] text-[#C66545] dark:text-[#E89174]">
                            LoRA: {item.activeLoras.join(", ")}
                          </div>
                        )}
                      </div>

                      <div className="flex items-center justify-between gap-1 border-t border-[#E5E2D9] pt-2 dark:border-[#2A2A27]">
                        <div className="flex items-center gap-1">
                          <a
                            href={item.dataUrl}
                            download={`tensa-${item.engine}-${item.seed}.png`}
                            className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2 py-1 text-[11px] font-medium text-[#57564F] transition hover:border-[#D97757] hover:text-[#141413] dark:border-[#2E2E2B] dark:text-[#A3A199] dark:hover:text-[#F4F3EE]"
                          >
                            <Download className="h-3 w-3" />
                            PNG
                          </a>
                          <button
                            type="button"
                            onClick={() => {
                              toggleCompareItem(item.id);
                              if (!compareMode && compareIds.length === 1 && !isCompared) {
                                setCompareMode(true);
                              }
                            }}
                            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                              isCompared
                                ? "border-[#D97757] bg-[#D97757]/15 text-[#C66545] dark:text-[#E89174]"
                                : "border-[#E5E2D9] text-[#57564F] hover:border-[#D97757] dark:border-[#2E2E2B] dark:text-[#A3A199]"
                            }`}
                          >
                            <Columns2 className="h-3 w-3" />
                            {isCompared ? "Pinned" : "Compare"}
                          </button>
                        </div>
                        <div className="flex items-center gap-0.5">
                          <button
                            type="button"
                            title="Reuse parameters"
                            onClick={() => handleReuseSettings(item)}
                            className="rounded-lg p-1.5 text-[#6B6A64] hover:bg-black/5 hover:text-[#141413] dark:text-[#9E9C94] dark:hover:bg-white/10"
                          >
                            <RotateCcw className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            title="Copy prompt"
                            onClick={() => void handleCopyPrompt(item)}
                            className="rounded-lg p-1.5 text-[#6B6A64] hover:bg-black/5 hover:text-[#141413] dark:text-[#9E9C94] dark:hover:bg-white/10"
                          >
                            {copiedId === item.id ? (
                              <Check className="h-3.5 w-3.5 text-emerald-500" />
                            ) : (
                              <Copy className="h-3.5 w-3.5" />
                            )}
                          </button>
                          <button
                            type="button"
                            title="Delete image"
                            onClick={() => handleDeleteItem(item.id)}
                            className="rounded-lg p-1.5 text-[#6B6A64] hover:bg-red-500/10 hover:text-red-500 dark:text-[#9E9C94]"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      </section>

      {/* Lightbox Zoom Modal */}
      {zoomedItem && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Zoomed image preview"
          onClick={() => setZoomedItem(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-xs"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="flex max-h-[92vh] w-full max-w-[92vw] flex-col overflow-hidden rounded-2xl border border-[#2E2E2B] bg-[#181816] text-[#F4F3EE] shadow-2xl"
          >
            <div className="flex items-center justify-between border-b border-[#2A2A27] px-4 py-2.5 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold">{zoomedItem.model}</span>
                <span className="font-mono text-[#9E9C94]">
                  {zoomedItem.size} · {zoomedItem.steps} steps · seed {zoomedItem.seed} ·{" "}
                  {formatLatency(zoomedItem.latencyMs)}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <a
                  href={zoomedItem.dataUrl}
                  download={`tensa-${zoomedItem.engine}-${zoomedItem.seed}.png`}
                  className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 text-xs font-medium text-white hover:bg-[#C66545]"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download PNG
                </a>
                <button
                  type="button"
                  aria-label="Close zoom preview"
                  onClick={() => setZoomedItem(null)}
                  className="rounded-lg p-1.5 text-[#9E9C94] hover:bg-white/10 hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>
            <div className="flex min-h-0 flex-1 items-center justify-center overflow-auto bg-[#0F0F0E] p-4">
              <img
                src={zoomedItem.dataUrl}
                alt={zoomedItem.prompt}
                className="max-h-[75vh] max-w-full object-contain"
              />
            </div>
            <div className="border-t border-[#2A2A27] px-4 py-2.5 text-xs text-[#C4C2BA]">
              {zoomedItem.prompt}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
