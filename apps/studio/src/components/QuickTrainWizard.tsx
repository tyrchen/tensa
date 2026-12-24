import { useCallback, useEffect, useRef, useState } from "react";
import {
  CheckCircle2,
  Play,
  Rocket,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Upload,
} from "lucide-react";
import {
  cancelOrDeleteTrainJob,
  fetchTrainJobs,
  mountLmAdapter,
  startTrainJob,
  subscribeTrainJobEvents,
  type BeforeAfterSample,
  type TrainJobInfo,
} from "../trainApi";

const SAMPLE_CSV = `question,answer
"Classify: My invoice #4021 was double charged.","{\\"category\\":\\"billing\\",\\"priority\\":\\"high\\"}"
"Classify: How do I reset my API token?","{\\"category\\":\\"account\\",\\"priority\\":\\"normal\\"}"
"Classify: Package arrived damaged in transit.","{\\"category\\":\\"shipping\\",\\"priority\\":\\"high\\"}"
"Classify: Can I upgrade from Pro to Team?","{\\"category\\":\\"billing\\",\\"priority\\":\\"normal\\"}"
"Classify: Login returns 500 on Safari.","{\\"category\\":\\"bug\\",\\"priority\\":\\"high\\"}"
"Classify: Where can I download my VAT receipt?","{\\"category\\":\\"billing\\",\\"priority\\":\\"low\\"}"
"Classify: Feature request: dark mode export.","{\\"category\\":\\"feature\\",\\"priority\\":\\"low\\"}"
"Classify: Webhook delivery timed out twice.","{\\"category\\":\\"bug\\",\\"priority\\":\\"high\\"}"
`;

interface LossPoint {
  step: number;
  trainNll?: number;
  valNll?: number;
}

function DualLossSvg({ points }: { points: LossPoint[] }) {
  const trainPts = points.filter((p) => p.trainNll !== undefined);
  const valPts = points.filter((p) => p.valNll !== undefined);
  if (trainPts.length === 0 && valPts.length === 0) {
    return (
      <div className="flex h-44 w-full items-center justify-center rounded-xl border border-dashed border-black/10 text-xs text-[#7D7B74] dark:border-white/10">
        Start a training job to stream live Train &amp; Validation NLL curves
      </div>
    );
  }
  const allVals = [
    ...trainPts.map((p) => p.trainNll as number),
    ...valPts.map((p) => p.valNll as number),
  ];
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const spanV = Math.max(maxV - minV, 1e-4);
  const maxStep = Math.max(...points.map((p) => p.step), 1);

  const w = 520;
  const h = 160;
  const padX = 14;
  const padY = 14;
  const toX = (s: number) => padX + (s / maxStep) * (w - padX * 2);
  const toY = (v: number) => h - padY - ((v - minV) / spanV) * (h - padY * 2);

  const trainPath = trainPts
    .map((p, i) => `${i === 0 ? "M" : "L"}${toX(p.step).toFixed(1)},${toY(p.trainNll as number).toFixed(1)}`)
    .join(" ");
  const valPath = valPts
    .map((p, i) => `${i === 0 ? "M" : "L"}${toX(p.step).toFixed(1)},${toY(p.valNll as number).toFixed(1)}`)
    .join(" ");

  return (
    <div className="w-full rounded-xl border border-black/8 bg-[#FAF9F5] p-3 dark:border-white/10 dark:bg-[#141413]">
      <div className="mb-2 flex items-center justify-between text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#D97757]" />
            Train NLL
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#10B981]" />
            Val NLL (held-out)
          </span>
        </div>
        <span className="font-mono">
          range {minV.toFixed(3)} – {maxV.toFixed(3)}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="h-40 w-full">
        {trainPath && (
          <path d={trainPath} fill="none" stroke="#D97757" strokeWidth="2.2" strokeLinecap="round" />
        )}
        {valPath && (
          <path
            d={valPath}
            fill="none"
            stroke="#10B981"
            strokeWidth="2.2"
            strokeDasharray="5 3"
            strokeLinecap="round"
          />
        )}
        {valPts.map((p) => (
          <circle
            key={`v-${p.step}`}
            cx={toX(p.step)}
            cy={toY(p.valNll as number)}
            r="3.2"
            fill="#10B981"
          />
        ))}
      </svg>
    </div>
  );
}

export function QuickTrainWizard({
  onNotice,
  onError,
}: {
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
}) {
  const [model, setModel] = useState("./model");
  const [outDir, setOutDir] = useState("./peft_quick_out");
  const [inlineFormat, setInlineFormat] = useState<"jsonl" | "csv" | "tsv" | "md" | "txt">("csv");
  const [inlineData, setInlineData] = useState(SAMPLE_CSV);
  const [showOverrides, setShowOverrides] = useState(false);
  const [quantOverride, setQuantOverride] = useState<"" | "q4" | "q8" | "bf16">("");
  const [epochsOverride, setEpochsOverride] = useState("");
  const [rankOverride, setRankOverride] = useState("");

  const [jobs, setJobs] = useState<TrainJobInfo[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [lossPoints, setLossPoints] = useState<LossPoint[]>([]);
  const [liveComparisons, setLiveComparisons] = useState<BeforeAfterSample[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [mounting, setMounting] = useState(false);
  const [adapterName, setAdapterName] = useState("quick-ft");
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const refreshJobs = useCallback(async () => {
    const list = await fetchTrainJobs();
    setJobs(list);
    setActiveJobId((prev) => prev ?? list[0]?.jobId ?? null);
  }, []);

  useEffect(() => {
    void refreshJobs();
    const id = window.setInterval(() => {
      void refreshJobs();
    }, 3000);
    return () => window.clearInterval(id);
  }, [refreshJobs]);

  const activeJob = jobs.find((j) => j.jobId === activeJobId) ?? jobs[0] ?? null;

  useEffect(() => {
    if (!activeJobId) return;
    const unsub = subscribeTrainJobEvents(activeJobId, (ev) => {
      const ty = String(ev.type ?? "");
      if (ty === "step" && typeof ev.step === "number" && typeof ev.train_nll === "number") {
        setLossPoints((prev) => [
          ...prev.slice(-240),
          { step: ev.step as number, trainNll: ev.train_nll as number },
        ]);
      } else if (ty === "eval" && typeof ev.val_nll === "number") {
        setLossPoints((prev) => {
          const lastStep = prev[prev.length - 1]?.step ?? Number(ev.epoch ?? 1);
          return [...prev.slice(-240), { step: lastStep, valNll: ev.val_nll as number }];
        });
      } else if (ty === "comparison" && Array.isArray(ev.samples)) {
        setLiveComparisons(ev.samples as BeforeAfterSample[]);
      } else if (ty === "completed") {
        void refreshJobs();
      }
    });
    return unsub;
  }, [activeJobId, refreshJobs]);

  const handleFilePick = async (file: File) => {
    const text = await file.text();
    setInlineData(text);
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".csv")) setInlineFormat("csv");
    else if (lower.endsWith(".tsv")) setInlineFormat("tsv");
    else if (lower.endsWith(".md")) setInlineFormat("md");
    else if (lower.endsWith(".txt")) setInlineFormat("txt");
    else setInlineFormat("jsonl");
    onNotice(`Loaded ${file.name} (${(file.size / 1024).toFixed(1)} KiB)`);
  };

  const handleStart = async () => {
    onError(null);
    onNotice(null);
    setSubmitting(true);
    setLossPoints([]);
    setLiveComparisons([]);
    try {
      const payload = {
        model: model.trim(),
        outDir: outDir.trim(),
        inlineData,
        inlineFormat,
        ...(quantOverride ? { quant: quantOverride } : {}),
        ...(epochsOverride.trim() ? { epochs: Number(epochsOverride) } : {}),
        ...(rankOverride.trim() ? { rank: Number(rankOverride) } : {}),
      };
      const created = await startTrainJob(payload);
      setActiveJobId(created.jobId);
      setJobs((prev) => [created, ...prev.filter((j) => j.jobId !== created.jobId)]);
      onNotice(`Training job ${created.jobId} launched (${created.rationale})`);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancelOrDelete = async (jobId: string) => {
    try {
      await cancelOrDeleteTrainJob(jobId);
      await refreshJobs();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleMount = async (dir: string) => {
    onError(null);
    onNotice(null);
    setMounting(true);
    try {
      await mountLmAdapter(adapterName.trim() || "quick-ft", dir);
      onNotice(
        `Mounted PEFT adapter "${adapterName.trim() || "quick-ft"}" into live /v1/lm/chat/completions`,
      );
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setMounting(false);
    }
  };

  const comparisons = activeJob?.report?.comparisons ?? liveComparisons;

  return (
    <div className="w-full min-w-0 space-y-5">
      {/* Row 1: 12-col split — Left 6: One-Click Job Form; Right 6: Live Progress & Curves */}
      <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-6 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <Sparkles className="h-4 w-4 text-[#D97757]" />
              One-Click Fine-Tuning (Auto-Config)
            </h2>
            <div className="flex items-center gap-2">
              <input
                ref={fileInputRef}
                type="file"
                accept=".jsonl,.csv,.tsv,.md,.txt"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleFilePick(f);
                }}
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1 text-xs font-medium text-[#141413] hover:bg-black/5 dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
              >
                <Upload className="h-3.5 w-3.5" />
                Upload CSV / JSONL / MD
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            <label className="flex flex-col gap-1 text-xs">
              <span className="font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                Base Model Directory
              </span>
              <input
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder="/path/to/qwen3-1.7b"
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
              />
            </label>
            <label className="flex flex-col gap-1 text-xs">
              <span className="font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                Output Adapter Directory
              </span>
              <input
                value={outDir}
                onChange={(e) => setOutDir(e.target.value)}
                placeholder="./peft_quick_out"
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
              />
            </label>
          </div>

          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-[#6B6A64] dark:text-[#9E9C94]">
              Training Examples (CSV, JSONL, Alpaca, ShareGPT, or Markdown)
            </span>
            <select
              value={inlineFormat}
              onChange={(e) =>
                setInlineFormat(e.target.value as "jsonl" | "csv" | "tsv" | "md" | "txt")
              }
              className="rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-1 text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
            >
              <option value="csv">CSV</option>
              <option value="jsonl">JSONL</option>
              <option value="tsv">TSV</option>
              <option value="md">Markdown</option>
              <option value="txt">Plain Text</option>
            </select>
          </div>

          <textarea
            value={inlineData}
            onChange={(e) => setInlineData(e.target.value)}
            rows={7}
            className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] p-3 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
          />

          <button
            type="button"
            onClick={() => setShowOverrides((v) => !v)}
            className="inline-flex w-fit items-center gap-1.5 text-xs text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            {showOverrides ? "Hide optional overrides" : "Optional hyperparameter overrides (auto by default)"}
          </button>

          {showOverrides && (
            <div className="grid grid-cols-3 gap-2.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 dark:border-white/10 dark:bg-[#141413]">
              <label className="flex flex-col gap-1 text-[11px]">
                <span className="text-[#6B6A64]">Quant</span>
                <select
                  value={quantOverride}
                  onChange={(e) =>
                    setQuantOverride(e.target.value as "" | "q4" | "q8" | "bf16")
                  }
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#1A1917]"
                >
                  <option value="">Auto</option>
                  <option value="q4">Q4 QLoRA</option>
                  <option value="q8">Q8 QLoRA</option>
                  <option value="bf16">BF16</option>
                </select>
              </label>
              <label className="flex flex-col gap-1 text-[11px]">
                <span className="text-[#6B6A64]">Rank r</span>
                <input
                  value={rankOverride}
                  onChange={(e) => setRankOverride(e.target.value)}
                  placeholder="Auto"
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
              <label className="flex flex-col gap-1 text-[11px]">
                <span className="text-[#6B6A64]">Epochs</span>
                <input
                  value={epochsOverride}
                  onChange={(e) => setEpochsOverride(e.target.value)}
                  placeholder="Auto"
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
            </div>
          )}

          <button
            type="button"
            disabled={submitting || !model.trim() || !outDir.trim() || !inlineData.trim()}
            onClick={() => void handleStart()}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#D97757] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#C96848] disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {submitting ? "Launching GPU Job..." : "Start Auto Fine-Tuning"}
          </button>
        </div>

        {/* Right 6 cols: Live Job Status, Progress Bar & Dual Train/Val Curves */}
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-6 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Live Job Telemetry &amp; Held-Out Validation
              </h2>
              <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Automatic 90/10 val split, zero-VRAM best checkpoint snapshot &amp; early stopping
              </p>
            </div>
            {activeJob && (
              <span
                className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-medium ${
                  activeJob.status === "completed"
                    ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                    : activeJob.status === "failed"
                      ? "bg-red-500/15 text-red-700 dark:text-red-300"
                      : "bg-[#D97757]/15 text-[#D97757]"
                }`}
              >
                {activeJob.status} · {(activeJob.progress * 100).toFixed(0)}%
              </span>
            )}
          </div>

          {activeJob && (
            <div className="space-y-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-[11px] text-[#6B6A64]">
                  {activeJob.jobId} · {activeJob.quant} r={activeJob.rank} · epoch{" "}
                  {activeJob.currentEpoch}/{activeJob.epochs} (step {activeJob.step}/
                  {activeJob.totalSteps || "…"})
                </span>
                <button
                  type="button"
                  onClick={() => void handleCancelOrDelete(activeJob.jobId)}
                  className="inline-flex items-center gap-1 rounded-lg border border-black/10 px-2 py-0.5 text-[11px] text-[#6B6A64] hover:text-red-600 dark:border-white/12"
                >
                  {activeJob.status === "running" ? (
                    <>
                      <Square className="h-3 w-3" /> Stop
                    </>
                  ) : (
                    <>
                      <Trash2 className="h-3 w-3" /> Clear
                    </>
                  )}
                </button>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-black/8 dark:bg-white/10">
                <div
                  className="h-full rounded-full bg-[#D97757] transition-all duration-300"
                  style={{ width: `${Math.min(100, Math.max(2, activeJob.progress * 100))}%` }}
                />
              </div>
              <div className="flex flex-wrap items-center gap-4 font-mono text-[11px]">
                <span>
                  train_nll:{" "}
                  <strong className="text-[#D97757]">
                    {activeJob.trainNll !== undefined ? activeJob.trainNll.toFixed(4) : "—"}
                  </strong>
                </span>
                <span>
                  best_val_nll:{" "}
                  <strong className="text-emerald-600 dark:text-emerald-400">
                    {activeJob.bestValNll !== undefined ? activeJob.bestValNll.toFixed(4) : "—"}
                  </strong>
                </span>
              </div>
              {activeJob.error && (
                <div className="rounded-lg bg-red-500/10 px-2.5 py-1.5 text-[11px] text-red-700 dark:text-red-300">
                  {activeJob.error}
                </div>
              )}
              {activeJob.status === "completed" && (
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <input
                    value={adapterName}
                    onChange={(e) => setAdapterName(e.target.value)}
                    placeholder="adapter name"
                    className="w-36 rounded-lg border border-black/10 bg-white px-2.5 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                  />
                  <button
                    type="button"
                    disabled={mounting}
                    onClick={() => void handleMount(activeJob.outDir)}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1 text-xs font-medium text-white hover:bg-emerald-700 disabled:opacity-50"
                  >
                    <Rocket className="h-3.5 w-3.5" />
                    {mounting ? "Mounting..." : "Mount to Live Inference"}
                  </button>
                </div>
              )}
            </div>
          )}

          <DualLossSvg points={lossPoints} />
        </div>
      </div>

      {/* Row 2: Automatic Before vs After Held-Out Validation Comparison Cards */}
      {comparisons.length > 0 && (
        <div className="w-full min-w-0 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="mb-3 flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            <h2 className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Before vs After — Held-Out Validation Samples
            </h2>
          </div>
          <div className="grid w-full grid-cols-1 gap-3 lg:grid-cols-3">
            {comparisons.map((c, idx) => (
              <div
                key={`cmp-${idx}`}
                className="flex min-w-0 flex-col gap-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]"
              >
                <div className="font-medium text-[#141413] dark:text-[#F4F3EE]">
                  Prompt: <span className="font-mono font-normal">{c.prompt}</span>
                </div>
                <div className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Expected: <span className="font-mono">{c.expected}</span>
                </div>
                <div className="rounded-lg border border-black/8 bg-white p-2 dark:border-white/10 dark:bg-[#1A1917]">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
                    Base Model (Before)
                  </div>
                  <div className="mt-0.5 break-words font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                    {c.baseOutput || "(empty)"}
                  </div>
                </div>
                <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-2">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-emerald-700 dark:text-emerald-300">
                    Fine-Tuned (After)
                  </div>
                  <div className="mt-0.5 break-words font-mono text-[11px] text-[#141413] dark:text-[#F4F3EE]">
                    {c.tunedOutput || "(empty)"}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
