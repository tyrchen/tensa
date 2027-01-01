import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Check,
  ClipboardPaste,
  Copy,
  Grid3x3,
  Loader2,
  Minus,
  Plus,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  createEmbeddings,
  fetchAllModels,
  rerankDocuments,
  type RerankResultEntry,
} from "../api";
import { copyTextToClipboard } from "../clipboard";
import type { ModelSnapshot } from "../runtimeApi";
import type { ModelAliasInfo } from "../types";

interface EmbedRerankPageProps {
  models: ModelSnapshot[];
  onModelActivity: () => void;
}

type WorkbenchTab = "embeddings" | "rerank";

interface EmbedResultState {
  model: string;
  texts: string[];
  vectors: number[][];
  dimension: number;
  promptTokens: number;
  latencyMs: number;
}

interface RerankResultState {
  id: string;
  model: string;
  query: string;
  sourceDocs: string[];
  results: RerankResultEntry[];
  totalTokens: number;
  latencyMs: number;
}

const EMBED_PRESET_MODELS = [
  "embeddinggemma-2",
  "Qwen/Qwen3-Embedding-0.6B",
  "Qwen/Qwen3-Embedding-4B",
];

const RERANK_PRESET_MODELS = [
  "qwen3-reranker",
  "Qwen/Qwen3-Reranker-0.6B",
  "Qwen/Qwen3-Reranker-4B",
];

const EMBED_TASKS = [
  { value: "", label: "Default (none)" },
  { value: "Retrieval-query", label: "Retrieval-query" },
  { value: "Retrieval-document", label: "Retrieval-document" },
  { value: "STS", label: "STS (Semantic Similarity)" },
  { value: "Clustering", label: "Clustering" },
  { value: "Classification", label: "Classification" },
];

const EMBED_SAMPLES: Array<{ label: string; lines: string[] }> = [
  {
    label: "Semantic Clusters",
    lines: [
      "Apple Silicon Metal GPU shader execution for matrix multiplication",
      "NVIDIA CUDA Tensor Core FP8 kernel optimization for transformers",
      "Pour-over coffee extraction with freshly roasted Ethiopian beans",
      "Espresso brewing pressure and crema balance in Italian cafes",
      "Rust borrow checker eliminates data races at compile time",
    ],
  },
  {
    label: "Retrieval Pairs",
    lines: [
      "How does Matryoshka Representation Learning shrink embedding vectors?",
      "MRL trains nested prefixes so embeddings can be truncated from 768 to 256 dims.",
      "Flow-matching Euler schedulers denoise latent images in 8 steps.",
      "Cosine similarity compares normalized dense vectors across queries and docs.",
    ],
  },
];

const RERANK_SAMPLE = {
  query: "How does tensa avoid PyTorch overhead for single-GPU inference and training?",
  documents: [
    "Fresh sourdough bread requires a 24-hour cold fermentation cycle for crisp crust.",
    "Tensa runs a single-binary Rust engine directly on Apple Metal and NVIDIA CUDA with zero PyTorch runtime.",
    "Weather forecasts predict light coastal fog across San Francisco through the afternoon.",
    "Shared base weights and unified KV caches let inference rollouts feed QAT and LoRA fine-tuning in-process.",
    "PostgreSQL B-tree indexes accelerate range scans over ordered integer columns.",
  ],
};

/** Computes exact cosine similarity between two dense float vectors in `[-1, 1]`. */
export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom === 0 || !Number.isFinite(denom)) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

/** Builds an `N x N` symmetric pairwise cosine similarity matrix. */
export function buildSimilarityMatrix(vectors: readonly (readonly number[])[]): number[][] {
  const n = vectors.length;
  const matrix: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) {
    matrix[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const sim = cosineSimilarity(vectors[i], vectors[j]);
      matrix[i][j] = sim;
      matrix[j][i] = sim;
    }
  }
  return matrix;
}

function l2Norm(vec: readonly number[]): number {
  let sum = 0;
  for (const v of vec) sum += v * v;
  return Math.sqrt(sum);
}

function formatLatency(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

function heatmapCellStyle(score: number): { backgroundColor: string; color: string } {
  const clamped = Math.max(-1, Math.min(1, score));
  if (clamped >= 0) {
    const alpha = 0.08 + clamped * 0.78;
    return {
      backgroundColor: `rgba(217, 119, 87, ${alpha.toFixed(3)})`,
      color: clamped >= 0.55 ? "#ffffff" : "inherit",
    };
  }
  const alpha = 0.08 + Math.abs(clamped) * 0.65;
  return {
    backgroundColor: `rgba(59, 130, 246, ${alpha.toFixed(3)})`,
    color: Math.abs(clamped) >= 0.55 ? "#ffffff" : "inherit",
  };
}

function isRerankModel(id: string, family?: string): boolean {
  const probe = `${id} ${family ?? ""}`.toLowerCase();
  return probe.includes("rerank");
}

function isEmbedOnlyModel(id: string, family?: string, caps?: readonly string[]): boolean {
  if (isRerankModel(id, family)) return false;
  const probe = `${id} ${family ?? ""}`.toLowerCase();
  if (probe.includes("embed") || probe.includes("embeddinggemma")) return true;
  return Boolean(caps?.includes("embed"));
}

export function EmbedRerankPage({ models, onModelActivity }: EmbedRerankPageProps) {
  const [activeTab, setActiveTab] = useState<WorkbenchTab>("embeddings");
  const [apiModels, setApiModels] = useState<ModelAliasInfo[]>([]);

  // Embeddings state
  const [embedModel, setEmbedModel] = useState<string>("");
  const [embedInputText, setEmbedInputText] = useState<string>(EMBED_SAMPLES[0].lines.join("\n"));
  const [embedDimensions, setEmbedDimensions] = useState<string>("");
  const [embedTask, setEmbedTask] = useState<string>("");
  const [embedNormalize, setEmbedNormalize] = useState<boolean>(true);
  const [embedLoading, setEmbedLoading] = useState<boolean>(false);
  const [embedError, setEmbedError] = useState<string | null>(null);
  const [embedResult, setEmbedResult] = useState<EmbedResultState | null>(null);
  const [selectedCell, setSelectedCell] = useState<{ row: number; col: number } | null>(null);
  const [copiedVectors, setCopiedVectors] = useState<boolean>(false);

  // Reranker state
  const [rerankModel, setRerankModel] = useState<string>("");
  const [rerankQuery, setRerankQuery] = useState<string>(RERANK_SAMPLE.query);
  const [rerankInstruction, setRerankInstruction] = useState<string>("");
  const [rerankTopN, setRerankTopN] = useState<string>("");
  const [rerankDocs, setRerankDocs] = useState<string[]>(RERANK_SAMPLE.documents);
  const [bulkOpen, setBulkOpen] = useState<boolean>(false);
  const [bulkDraft, setBulkDraft] = useState<string>("");
  const [rerankLoading, setRerankLoading] = useState<boolean>(false);
  const [rerankError, setRerankError] = useState<string | null>(null);
  const [rerankResult, setRerankResult] = useState<RerankResultState | null>(null);

  useEffect(() => {
    let active = true;
    void fetchAllModels().then((all) => {
      if (active) setApiModels(all);
    });
    return () => {
      active = false;
    };
  }, []);

  const embedModelOptions = useMemo(() => {
    const ids = new Set<string>();
    for (const snap of models) {
      if (isEmbedOnlyModel(snap.descriptor.id, snap.descriptor.family, snap.descriptor.capabilities)) {
        ids.add(snap.descriptor.id);
      }
    }
    for (const m of apiModels) {
      if (isEmbedOnlyModel(m.id, m.tensa?.descriptor?.family, m.tensa?.descriptor?.capabilities)) {
        ids.add(m.id);
      }
    }
    for (const preset of EMBED_PRESET_MODELS) {
      ids.add(preset);
    }
    return Array.from(ids);
  }, [models, apiModels]);

  const rerankModelOptions = useMemo(() => {
    const ids = new Set<string>();
    for (const snap of models) {
      if (
        isRerankModel(snap.descriptor.id, snap.descriptor.family) ||
        snap.descriptor.capabilities.includes("rerank")
      ) {
        ids.add(snap.descriptor.id);
      }
    }
    for (const m of apiModels) {
      if (
        isRerankModel(m.id, m.tensa?.descriptor?.family) ||
        m.tensa?.descriptor?.capabilities?.includes("rerank")
      ) {
        ids.add(m.id);
      }
    }
    for (const preset of RERANK_PRESET_MODELS) {
      ids.add(preset);
    }
    return Array.from(ids);
  }, [models, apiModels]);

  useEffect(() => {
    if (!embedModel && embedModelOptions.length > 0) {
      setEmbedModel(embedModelOptions[0]);
    }
  }, [embedModel, embedModelOptions]);

  useEffect(() => {
    if (!rerankModel && rerankModelOptions.length > 0) {
      setRerankModel(rerankModelOptions[0]);
    }
  }, [rerankModel, rerankModelOptions]);

  const embedLines = useMemo(
    () =>
      embedInputText
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter((line) => line.length > 0),
    [embedInputText],
  );

  const similarityMatrix = useMemo(
    () => (embedResult ? buildSimilarityMatrix(embedResult.vectors) : []),
    [embedResult],
  );

  const handleRunEmbeddings = useCallback(async () => {
    if (embedLines.length === 0) {
      setEmbedError("Enter at least one non-empty line to embed.");
      return;
    }
    setEmbedLoading(true);
    setEmbedError(null);
    const startedAt = performance.now();
    try {
      const parsedDims = embedDimensions.trim() ? Number(embedDimensions.trim()) : undefined;
      if (parsedDims !== undefined && (!Number.isInteger(parsedDims) || parsedDims <= 0)) {
        throw new Error("Matryoshka dimensions must be a positive integer.");
      }
      const resp = await createEmbeddings({
        model: embedModel || undefined,
        input: embedLines,
        dimensions: parsedDims,
        task: embedTask || undefined,
        normalize: embedNormalize,
        encoding_format: "float",
      });
      const latencyMs = Math.max(1, performance.now() - startedAt);
      const sorted = [...(resp.data ?? [])].sort((a, b) => a.index - b.index);
      const vectors = sorted.map((item) => item.embedding);
      const dimension = vectors[0]?.length ?? 0;
      setEmbedResult({
        model: resp.model || embedModel,
        texts: embedLines,
        vectors,
        dimension,
        promptTokens: resp.usage?.prompt_tokens ?? 0,
        latencyMs,
      });
      setSelectedCell(vectors.length >= 2 ? { row: 0, col: 1 } : null);
      onModelActivity();
    } catch (err) {
      setEmbedError(err instanceof Error ? err.message : String(err));
    } finally {
      setEmbedLoading(false);
    }
  }, [embedLines, embedDimensions, embedModel, embedTask, embedNormalize, onModelActivity]);

  const handleCopyVectors = async () => {
    if (!embedResult) return;
    await copyTextToClipboard(
      JSON.stringify(
        {
          model: embedResult.model,
          dimension: embedResult.dimension,
          similarityMatrix,
          vectors: embedResult.vectors,
        },
        null,
        2,
      ),
    );
    setCopiedVectors(true);
    window.setTimeout(() => setCopiedVectors(false), 1500);
  };

  const handleRunRerank = useCallback(async () => {
    const query = rerankQuery.trim();
    const cleanDocs = rerankDocs.map((d) => d.trim()).filter((d) => d.length > 0);
    if (!query) {
      setRerankError("Please enter a query to score against.");
      return;
    }
    if (cleanDocs.length === 0) {
      setRerankError("Add at least one non-empty candidate document.");
      return;
    }
    setRerankLoading(true);
    setRerankError(null);
    const startedAt = performance.now();
    try {
      const parsedTopN = rerankTopN.trim() ? Number(rerankTopN.trim()) : undefined;
      if (parsedTopN !== undefined && (!Number.isInteger(parsedTopN) || parsedTopN <= 0)) {
        throw new Error("top_n must be a positive integer.");
      }
      const resp = await rerankDocuments({
        model: rerankModel || undefined,
        query,
        documents: cleanDocs,
        top_n: parsedTopN,
        return_documents: true,
        instruction: rerankInstruction.trim() || undefined,
      });
      const latencyMs = Math.max(1, performance.now() - startedAt);
      setRerankResult({
        id: resp.id,
        model: resp.model || rerankModel,
        query,
        sourceDocs: cleanDocs,
        results: resp.results ?? [],
        totalTokens: resp.usage?.total_tokens ?? 0,
        latencyMs,
      });
      onModelActivity();
    } catch (err) {
      setRerankError(err instanceof Error ? err.message : String(err));
    } finally {
      setRerankLoading(false);
    }
  }, [rerankQuery, rerankDocs, rerankTopN, rerankModel, rerankInstruction, onModelActivity]);

  const handleApplyBulkPaste = (mode: "replace" | "append") => {
    const lines = bulkDraft
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    if (lines.length === 0) {
      setBulkOpen(false);
      return;
    }
    setRerankDocs((prev) => (mode === "replace" ? lines : [...prev, ...lines]));
    setBulkDraft("");
    setBulkOpen(false);
  };

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 flex-col overflow-hidden bg-[#FAF9F5] text-[#141413] dark:bg-[#141413] dark:text-[#F4F3EE]">
      {/* Full-Width Header + Segmented Workbench Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E5E2D9] bg-[#F2EFE7]/75 px-5 py-3 dark:border-[#2A2A27] dark:bg-[#181816]">
        <div className="flex items-center gap-2.5">
          <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#D97757]/15 text-[#C66545] dark:text-[#E89174]">
            {activeTab === "embeddings" ? (
              <Grid3x3 className="h-4 w-4" />
            ) : (
              <ArrowUpDown className="h-4 w-4" />
            )}
          </span>
          <div>
            <h1 className="text-sm font-semibold leading-tight">Embeddings &amp; Reranker</h1>
            <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              EmbeddingGemma-2 · Qwen3-Embedding · Qwen3-Reranker
            </p>
          </div>
        </div>

        <div
          role="tablist"
          aria-label="Embeddings and Reranker mode"
          className="inline-flex rounded-xl border border-[#E5E2D9] bg-white p-1 dark:border-[#2E2E2B] dark:bg-[#141413]"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "embeddings"}
            onClick={() => setActiveTab("embeddings")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              activeTab === "embeddings"
                ? "bg-[#D97757] text-white shadow-2xs"
                : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
            }`}
          >
            <Grid3x3 className="h-3.5 w-3.5" />
            <span>Embeddings &amp; Similarity</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "rerank"}
            onClick={() => setActiveTab("rerank")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              activeTab === "rerank"
                ? "bg-[#D97757] text-white shadow-2xs"
                : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
            }`}
          >
            <ArrowUpDown className="h-3.5 w-3.5" />
            <span>Reranker (/v1/rerank)</span>
          </button>
        </div>
      </div>

      {/* TAB 1: EMBEDDINGS & SIMILARITY MATRIX */}
      {activeTab === "embeddings" ? (
        <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden lg:flex-row">
          {/* Left Input Panel */}
          <div className="flex w-full shrink-0 flex-col border-b border-[#E5E2D9] bg-[#F2EFE7]/45 lg:w-[420px] lg:border-r lg:border-b-0 dark:border-[#2A2A27] dark:bg-[#171715]">
            <div className="flex-1 space-y-4 overflow-y-auto p-4">
              <div>
                <label
                  htmlFor="embed-model-select"
                  className="mb-1.5 block text-xs font-semibold"
                >
                  Embedding Model
                </label>
                <select
                  id="embed-model-select"
                  aria-label="Embedding Model"
                  value={embedModel}
                  onChange={(e) => setEmbedModel(e.target.value)}
                  className="w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-xs font-medium outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
                >
                  {embedModelOptions.map((id) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label
                    htmlFor="embed-dimensions-input"
                    className="mb-1 block text-xs font-medium"
                  >
                    MRL Dimensions
                  </label>
                  <input
                    id="embed-dimensions-input"
                    aria-label="MRL Dimensions"
                    type="number"
                    min={1}
                    placeholder="Native full"
                    value={embedDimensions}
                    onChange={(e) => setEmbedDimensions(e.target.value)}
                    className="w-full rounded-xl border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
                  />
                </div>
                <div>
                  <label htmlFor="embed-task-select" className="mb-1 block text-xs font-medium">
                    Task Prompt
                  </label>
                  <select
                    id="embed-task-select"
                    aria-label="Task Prompt"
                    value={embedTask}
                    onChange={(e) => setEmbedTask(e.target.value)}
                    className="w-full rounded-xl border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
                  >
                    {EMBED_TASKS.map((t) => (
                      <option key={t.value} value={t.value}>
                        {t.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <label className="flex cursor-pointer items-center gap-2 text-xs text-[#57564F] dark:text-[#A3A199]">
                <input
                  type="checkbox"
                  checked={embedNormalize}
                  onChange={(e) => setEmbedNormalize(e.target.checked)}
                  className="accent-[#D97757]"
                />
                L2-normalize output vectors
              </label>

              <div>
                <div className="mb-1.5 flex items-center justify-between">
                  <label htmlFor="embed-batch-input" className="text-xs font-semibold">
                    Batch Inputs (one per line)
                  </label>
                  <span className="font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                    {embedLines.length} items
                  </span>
                </div>
                <textarea
                  id="embed-batch-input"
                  aria-label="Batch Inputs"
                  rows={10}
                  value={embedInputText}
                  onChange={(e) => setEmbedInputText(e.target.value)}
                  placeholder="Enter one sentence or paragraph per line..."
                  className="w-full resize-y rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 font-sans text-xs leading-relaxed outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
                />
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {EMBED_SAMPLES.map((sample) => (
                    <button
                      key={sample.label}
                      type="button"
                      onClick={() => setEmbedInputText(sample.lines.join("\n"))}
                      className="rounded-lg border border-[#E5E2D9] bg-white px-2 py-0.5 text-[10px] font-medium text-[#57564F] transition hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#222220] dark:text-[#A3A199]"
                    >
                      {sample.label}
                    </button>
                  ))}
                </div>
              </div>

              {embedError && (
                <div
                  role="alert"
                  className="flex items-start gap-2 rounded-xl border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300"
                >
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{embedError}</span>
                </div>
              )}
            </div>

            <div className="border-t border-[#E5E2D9] p-3.5 dark:border-[#2A2A27]">
              <button
                type="button"
                disabled={embedLoading || embedLines.length === 0}
                onClick={() => void handleRunEmbeddings()}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#D97757] px-4 py-2.5 text-xs font-semibold text-white transition hover:bg-[#C66545] disabled:opacity-50"
              >
                {embedLoading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Encoding {embedLines.length} texts…</span>
                  </>
                ) : (
                  <>
                    <Sparkles className="h-4 w-4" />
                    <span>Compute Embeddings</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Right Full-Width Similarity Heatmap & Vector Readout */}
          <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto p-5">
            {!embedResult ? (
              <div className="flex h-full min-h-[320px] w-full flex-col items-center justify-center rounded-2xl border border-dashed border-[#DDD9CE] bg-white/50 p-8 text-center dark:border-[#2A2A27] dark:bg-[#181816]/60">
                <Grid3x3 className="mb-3 h-9 w-9 text-[#D97757]/80" />
                <h2 className="text-base font-semibold">Pairwise Cosine Similarity Matrix</h2>
                <p className="mt-1.5 text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                  Run{" "}
                  <code className="rounded bg-black/5 px-1 py-0.5 font-mono dark:bg-white/10">
                    POST /v1/embeddings
                  </code>{" "}
                  to inspect vector dimensions, latency, and an interactive semantic heatmap across
                  your batch.
                </p>
              </div>
            ) : (
              <div className="w-full space-y-5">
                {/* Telemetry Readout */}
                <div className="grid w-full grid-cols-2 gap-3 md:grid-cols-4">
                  <div className="rounded-xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                    <div className="text-[10px] uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                      Model
                    </div>
                    <div className="mt-0.5 truncate font-mono text-xs font-semibold">
                      {embedResult.model}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                    <div className="text-[10px] uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                      Vector Dimension
                    </div>
                    <div className="mt-0.5 font-mono text-sm font-bold text-[#C66545] dark:text-[#E89174]">
                      {embedResult.dimension}d
                    </div>
                  </div>
                  <div className="rounded-xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                    <div className="text-[10px] uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                      Latency
                    </div>
                    <div className="mt-0.5 font-mono text-sm font-bold text-emerald-700 dark:text-emerald-300">
                      {formatLatency(embedResult.latencyMs)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                    <div className="text-[10px] uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                      Prompt Tokens
                    </div>
                    <div className="mt-0.5 font-mono text-sm font-bold">
                      {embedResult.promptTokens}
                    </div>
                  </div>
                </div>

                {/* Interactive Pairwise Cosine Similarity Heatmap */}
                <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-xs font-semibold">
                        Pairwise Cosine Similarity Heatmap
                      </h2>
                      <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                        Click any cell to compare the pair of source texts.
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => void handleCopyVectors()}
                      className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] font-medium hover:border-[#D97757] dark:border-[#2E2E2B]"
                    >
                      {copiedVectors ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-emerald-500" />
                          Copied JSON
                        </>
                      ) : (
                        <>
                          <Copy className="h-3.5 w-3.5" />
                          Copy JSON
                        </>
                      )}
                    </button>
                  </div>

                  <div className="w-full overflow-x-auto">
                    <table
                      aria-label="Pairwise Cosine Similarity Heatmap"
                      className="w-full border-separate border-spacing-1 text-xs"
                    >
                      <thead>
                        <tr>
                          <th className="p-1.5 text-left font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                            Input
                          </th>
                          {embedResult.texts.map((_, colIdx) => (
                            <th
                              key={colIdx}
                              className="min-w-[64px] p-1.5 text-center font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]"
                            >
                              #{colIdx + 1}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {similarityMatrix.map((row, rowIdx) => (
                          <tr key={rowIdx}>
                            <td className="max-w-[240px] truncate py-1.5 pr-2 text-left text-[11px] font-medium">
                              <span className="mr-1.5 font-mono text-[10px] text-[#8C897F]">
                                #{rowIdx + 1}
                              </span>
                              {embedResult.texts[rowIdx]}
                            </td>
                            {row.map((score, colIdx) => {
                              const isSelected =
                                selectedCell?.row === rowIdx && selectedCell?.col === colIdx;
                              const style = heatmapCellStyle(score);
                              return (
                                <td key={colIdx} className="p-0">
                                  <button
                                    type="button"
                                    onClick={() => setSelectedCell({ row: rowIdx, col: colIdx })}
                                    style={style}
                                    title={`#${rowIdx + 1} vs #${colIdx + 1}: ${score.toFixed(4)}`}
                                    className={`w-full rounded-lg px-2 py-2 text-center font-mono text-[11px] font-semibold transition ${
                                      isSelected
                                        ? "ring-2 ring-[#141413] dark:ring-white"
                                        : "hover:opacity-90"
                                    }`}
                                  >
                                    {score.toFixed(3)}
                                  </button>
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {selectedCell &&
                    similarityMatrix[selectedCell.row]?.[selectedCell.col] !== undefined && (
                      <div className="mt-4 rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3 text-xs dark:border-[#2E2E2B] dark:bg-[#141413]">
                        <div className="flex items-center justify-between">
                          <span className="font-semibold">
                            Pair Inspection: #{selectedCell.row + 1} × #{selectedCell.col + 1}
                          </span>
                          <span className="rounded-full bg-[#D97757]/15 px-2 py-0.5 font-mono text-xs font-bold text-[#C66545] dark:text-[#E89174]">
                            cos = {similarityMatrix[selectedCell.row][selectedCell.col].toFixed(4)}
                          </span>
                        </div>
                        <div className="mt-2 grid grid-cols-1 gap-2 md:grid-cols-2">
                          <div className="rounded-lg border border-[#E5E2D9] bg-white p-2 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                            <div className="font-mono text-[10px] text-[#8C897F]">
                              Text #{selectedCell.row + 1}
                            </div>
                            <div className="mt-0.5 text-[11px]">
                              {embedResult.texts[selectedCell.row]}
                            </div>
                          </div>
                          <div className="rounded-lg border border-[#E5E2D9] bg-white p-2 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                            <div className="font-mono text-[10px] text-[#8C897F]">
                              Text #{selectedCell.col + 1}
                            </div>
                            <div className="mt-0.5 text-[11px]">
                              {embedResult.texts[selectedCell.col]}
                            </div>
                          </div>
                        </div>
                      </div>
                    )}
                </div>

                {/* Vector Norms & Head Values */}
                <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                  <h3 className="mb-2.5 text-xs font-semibold">Vector Previews</h3>
                  <div className="space-y-2">
                    {embedResult.vectors.map((vec, idx) => (
                      <div
                        key={idx}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] px-3 py-2 text-xs dark:border-[#2E2E2B] dark:bg-[#141413]"
                      >
                        <div className="min-w-0 flex-1 truncate">
                          <span className="mr-2 font-mono text-[10px] text-[#8C897F]">
                            #{idx + 1}
                          </span>
                          <span>{embedResult.texts[idx]}</span>
                        </div>
                        <div className="font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                          ‖v‖₂={l2Norm(vec).toFixed(3)} · [
                          {vec
                            .slice(0, 4)
                            .map((v) => v.toFixed(3))
                            .join(", ")}
                          {vec.length > 4 ? ", …" : ""}]
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      ) : (
        /* TAB 2: RERANKER (/v1/rerank) */
        <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden lg:flex-row">
          {/* Left Query & Candidate Editor */}
          <div className="flex w-full shrink-0 flex-col border-b border-[#E5E2D9] bg-[#F2EFE7]/45 lg:w-[460px] lg:border-r lg:border-b-0 dark:border-[#2A2A27] dark:bg-[#171715]">
            <div className="flex-1 space-y-4 overflow-y-auto p-4">
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                <div className="sm:col-span-2">
                  <label
                    htmlFor="rerank-model-select"
                    className="mb-1 block text-xs font-semibold"
                  >
                    Reranker Model
                  </label>
                  <select
                    id="rerank-model-select"
                    aria-label="Reranker Model"
                    value={rerankModel}
                    onChange={(e) => setRerankModel(e.target.value)}
                    className="w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-xs font-medium outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
                  >
                    {rerankModelOptions.map((id) => (
                      <option key={id} value={id}>
                        {id}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label htmlFor="rerank-topn-input" className="mb-1 block text-xs font-semibold">
                    top_n
                  </label>
                  <input
                    id="rerank-topn-input"
                    aria-label="top_n"
                    type="number"
                    min={1}
                    max={128}
                    placeholder="All"
                    value={rerankTopN}
                    onChange={(e) => setRerankTopN(e.target.value)}
                    className="w-full rounded-xl border border-[#E5E2D9] bg-white px-2.5 py-2 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
                  />
                </div>
              </div>

              <div>
                <label htmlFor="rerank-query-input" className="mb-1 block text-xs font-semibold">
                  Query
                </label>
                <textarea
                  id="rerank-query-input"
                  aria-label="Rerank Query"
                  rows={2}
                  value={rerankQuery}
                  onChange={(e) => setRerankQuery(e.target.value)}
                  placeholder="Enter search query..."
                  className="w-full resize-none rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-xs leading-relaxed outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
                />
              </div>

              <div>
                <label
                  htmlFor="rerank-instruction-input"
                  className="mb-1 block text-xs font-medium text-[#57564F] dark:text-[#A3A199]"
                >
                  Custom Instruction (optional)
                </label>
                <input
                  id="rerank-instruction-input"
                  aria-label="Custom Instruction"
                  type="text"
                  value={rerankInstruction}
                  onChange={(e) => setRerankInstruction(e.target.value)}
                  placeholder="Default Qwen3-Reranker web retrieval instruction"
                  className="w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
                />
              </div>

              {/* Candidate Documents Editor */}
              <div>
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold">
                    Candidate Documents ({rerankDocs.length})
                  </span>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => setBulkOpen((v) => !v)}
                      className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-white px-2 py-1 text-[10px] font-medium hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
                    >
                      <ClipboardPaste className="h-3 w-3" />
                      Bulk Paste
                    </button>
                    <button
                      type="button"
                      onClick={() => setRerankDocs((prev) => [...prev, ""])}
                      className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-white px-2 py-1 text-[10px] font-medium hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
                    >
                      <Plus className="h-3 w-3" />
                      Add Doc
                    </button>
                  </div>
                </div>

                {bulkOpen && (
                  <div className="mb-2.5 space-y-2 rounded-xl border border-[#D97757]/50 bg-white p-2.5 dark:bg-[#1C1C1A]">
                    <textarea
                      aria-label="Bulk paste documents"
                      rows={4}
                      value={bulkDraft}
                      onChange={(e) => setBulkDraft(e.target.value)}
                      placeholder="Paste one candidate document per line..."
                      className="w-full resize-none rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                    />
                    <div className="flex items-center justify-end gap-1.5">
                      <button
                        type="button"
                        onClick={() => setBulkOpen(false)}
                        className="rounded-lg px-2 py-1 text-[11px] text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
                      >
                        Cancel
                      </button>
                      <button
                        type="button"
                        onClick={() => handleApplyBulkPaste("append")}
                        className="rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] font-medium hover:border-[#D97757] dark:border-[#2E2E2B]"
                      >
                        Append
                      </button>
                      <button
                        type="button"
                        onClick={() => handleApplyBulkPaste("replace")}
                        className="rounded-lg bg-[#D97757] px-2.5 py-1 text-[11px] font-medium text-white hover:bg-[#C66545]"
                      >
                        Replace All
                      </button>
                    </div>
                  </div>
                )}

                <div className="space-y-2">
                  {rerankDocs.map((doc, idx) => (
                    <div key={idx} className="flex items-start gap-1.5">
                      <span className="mt-2 w-6 shrink-0 text-right font-mono text-[10px] text-[#8C897F]">
                        #{idx}
                      </span>
                      <textarea
                        aria-label={`Candidate document ${idx + 1}`}
                        rows={2}
                        value={doc}
                        onChange={(e) => {
                          const val = e.target.value;
                          setRerankDocs((prev) => prev.map((d, i) => (i === idx ? val : d)));
                        }}
                        placeholder={`Candidate document #${idx}...`}
                        className="min-w-0 flex-1 resize-none rounded-xl border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs leading-relaxed outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1E1E1C]"
                      />
                      <button
                        type="button"
                        title={`Remove document ${idx}`}
                        disabled={rerankDocs.length <= 1}
                        onClick={() =>
                          setRerankDocs((prev) => prev.filter((_, i) => i !== idx))
                        }
                        className="mt-1.5 rounded-lg p-1 text-[#6B6A64] hover:bg-red-500/10 hover:text-red-500 disabled:opacity-30"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>

              {rerankError && (
                <div
                  role="alert"
                  className="flex items-start gap-2 rounded-xl border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300"
                >
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{rerankError}</span>
                </div>
              )}
            </div>

            <div className="border-t border-[#E5E2D9] p-3.5 dark:border-[#2A2A27]">
              <button
                type="button"
                disabled={rerankLoading || !rerankQuery.trim()}
                onClick={() => void handleRunRerank()}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#D97757] px-4 py-2.5 text-xs font-semibold text-white transition hover:bg-[#C66545] disabled:opacity-50"
              >
                {rerankLoading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Scoring {rerankDocs.length} candidates…</span>
                  </>
                ) : (
                  <>
                    <ArrowUpDown className="h-4 w-4" />
                    <span>Rerank Documents</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Right Full-Width Ranked Results Panel */}
          <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto p-5">
            {!rerankResult ? (
              <div className="flex h-full min-h-[320px] w-full flex-col items-center justify-center rounded-2xl border border-dashed border-[#DDD9CE] bg-white/50 p-8 text-center dark:border-[#2A2A27] dark:bg-[#181816]/60">
                <ArrowUpDown className="mb-3 h-9 w-9 text-[#D97757]/80" />
                <h2 className="text-base font-semibold">Cross-Encoder Relevance Ranking</h2>
                <p className="mt-1.5 text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                  Submit a query and candidates to{" "}
                  <code className="rounded bg-black/5 px-1 py-0.5 font-mono dark:bg-white/10">
                    POST /v1/rerank
                  </code>{" "}
                  for calibrated Qwen3-Reranker relevance scores and rank-delta tracking.
                </p>
              </div>
            ) : (
              <div className="w-full space-y-4">
                <div className="grid w-full grid-cols-2 gap-3 md:grid-cols-4">
                  <div className="rounded-xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                    <div className="text-[10px] uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                      Model
                    </div>
                    <div className="mt-0.5 truncate font-mono text-xs font-semibold">
                      {rerankResult.model}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                    <div className="text-[10px] uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                      Returned
                    </div>
                    <div className="mt-0.5 font-mono text-sm font-bold text-[#C66545] dark:text-[#E89174]">
                      {rerankResult.results.length} / {rerankResult.sourceDocs.length}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                    <div className="text-[10px] uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                      Latency
                    </div>
                    <div className="mt-0.5 font-mono text-sm font-bold text-emerald-700 dark:text-emerald-300">
                      {formatLatency(rerankResult.latencyMs)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2A2A27] dark:bg-[#1C1C1A]">
                    <div className="text-[10px] uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                      Total Tokens
                    </div>
                    <div className="mt-0.5 font-mono text-sm font-bold">
                      {rerankResult.totalTokens}
                    </div>
                  </div>
                </div>

                <div className="space-y-3">
                  {rerankResult.results.map((item, rankIdx) => {
                    const pct = Math.max(0, Math.min(100, item.relevance_score * 100));
                    // Positive delta means the document moved UP from its original position.
                    const delta = item.index - rankIdx;
                    const docText =
                      item.document?.text ?? rerankResult.sourceDocs[item.index] ?? "";

                    return (
                      <article
                        key={`${item.index}-${rankIdx}`}
                        className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2A2A27] dark:bg-[#1C1C1A]"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="inline-flex h-6 min-w-7 items-center justify-center rounded-lg bg-[#D97757]/15 px-1.5 font-mono text-xs font-bold text-[#C66545] dark:text-[#E89174]">
                              #{rankIdx + 1}
                            </span>
                            <span className="rounded-md border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-0.5 font-mono text-[10px] text-[#6B6A64] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#9E9C94]">
                              orig #{item.index}
                            </span>
                            {delta > 0 ? (
                              <span className="inline-flex items-center gap-0.5 rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                                <ArrowUp className="h-3 w-3" />+{delta}
                              </span>
                            ) : delta < 0 ? (
                              <span className="inline-flex items-center gap-0.5 rounded-full bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                                <ArrowDown className="h-3 w-3" />
                                {delta}
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-0.5 rounded-full bg-black/5 px-2 py-0.5 font-mono text-[10px] font-medium text-[#6B6A64] dark:bg-white/10 dark:text-[#9E9C94]">
                                <Minus className="h-3 w-3" />0
                              </span>
                            )}
                          </div>

                          <span className="font-mono text-sm font-bold">
                            {item.relevance_score.toFixed(4)}
                          </span>
                        </div>

                        {/* Relevance Score Bar */}
                        <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-[#ECE8DD] dark:bg-[#2A2A27]">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-[#D97757] to-emerald-500 transition-all duration-300"
                            style={{ width: `${pct.toFixed(1)}%` }}
                          />
                        </div>

                        <p className="mt-2.5 text-xs leading-relaxed text-[#141413] dark:text-[#F4F3EE]">
                          {docText}
                        </p>
                      </article>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
