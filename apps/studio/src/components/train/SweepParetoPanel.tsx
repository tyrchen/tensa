import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Award,
  Loader2,
  Play,
  RefreshCw,
  Rocket,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import {
  createTrainSweep,
  fetchTrainSweeps,
  promoteTrainArtifact,
  type SweepRecord,
  type SweepTrial,
} from "../../trainApi";

const RANK_OPTIONS = [4, 8, 16, 32, 64];
const LR_OPTIONS = [5e-5, 1e-4, 2e-4, 3e-4, 5e-4];
const BATCH_OPTIONS = [1, 2, 4, 8];
const QUANT_OPTIONS = ["q4", "dynamic_q4", "q8", "bf16"] as const;

function ParetoScatterSvg({
  sweep,
  xAxis,
  selectedTrialId,
  onSelectTrial,
}: {
  sweep: SweepRecord;
  xAxis: "vramMb" | "latencyMs";
  selectedTrialId: string | null;
  onSelectTrial: (t: SweepTrial) => void;
}) {
  const trials = sweep.trials;
  if (trials.length === 0) {
    return null;
  }

  const width = 720;
  const height = 270;
  const padL = 56;
  const padR = 24;
  const padT = 22;
  const padB = 42;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const xs = trials.map((t) => (xAxis === "vramMb" ? t.vramMb : t.latencyMs));
  const ys = trials.map((t) => t.valLoss);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = Math.max(maxX - minX, 1);
  const spanY = Math.max(maxY - minY, 0.05);

  const toX = (v: number) => padL + ((v - minX) / spanX) * innerW;
  const toY = (v: number) => padT + (1 - (v - minY) / spanY) * innerH;

  const frontierIds =
    xAxis === "vramMb" ? sweep.paretoFrontierIds : sweep.paretoLatencyFrontierIds;
  const frontierTrials = frontierIds
    .map((id) => trials.find((t) => t.trialId === id))
    .filter((t): t is SweepTrial => Boolean(t));

  const frontierPolyline = frontierTrials
    .map((t) => {
      const xv = xAxis === "vramMb" ? t.vramMb : t.latencyMs;
      return `${toX(xv).toFixed(1)},${toY(t.valLoss).toFixed(1)}`;
    })
    .join(" ");

  return (
    <div className="w-full rounded-xl border border-black/8 bg-[#FAF9F5] p-3 dark:border-white/10 dark:bg-[#141413]">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5 font-medium text-[#141413] dark:text-[#F4F3EE]">
            <span className="h-2.5 w-2.5 rounded-full bg-[#D97757]" />
            Pareto-Optimal ({frontierTrials.length})
          </span>
          <span className="inline-flex items-center gap-1.5 text-[#7D7B74]">
            <span className="h-2.5 w-2.5 rounded-full bg-[#9E9C94]/60" />
            Dominated ({trials.length - frontierTrials.length})
          </span>
        </div>
        <span className="font-mono text-[#7D7B74]">
          Lower-left is better (lower Val Loss &amp; lower{" "}
          {xAxis === "vramMb" ? "Peak VRAM" : "Latency"})
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-64 w-full overflow-visible">
        {/* Horizontal grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const yVal = minY + f * spanY;
          const y = toY(yVal);
          return (
            <g key={`y-${f}`}>
              <line
                x1={padL}
                y1={y}
                x2={width - padR}
                y2={y}
                stroke="currentColor"
                strokeOpacity="0.09"
                strokeDasharray="4 4"
              />
              <text
                x={padL - 8}
                y={y + 3}
                textAnchor="end"
                fontSize="10"
                fill="currentColor"
                opacity="0.6"
                fontFamily="monospace"
              >
                {yVal.toFixed(3)}
              </text>
            </g>
          );
        })}

        {/* Vertical grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const xVal = minX + f * spanX;
          const x = toX(xVal);
          return (
            <g key={`x-${f}`}>
              <line
                x1={x}
                y1={padT}
                x2={x}
                y2={height - padB}
                stroke="currentColor"
                strokeOpacity="0.08"
              />
              <text
                x={x}
                y={height - padB + 16}
                textAnchor="middle"
                fontSize="10"
                fill="currentColor"
                opacity="0.6"
                fontFamily="monospace"
              >
                {xAxis === "vramMb" ? `${Math.round(xVal)} MiB` : `${xVal.toFixed(1)} ms`}
              </text>
            </g>
          );
        })}

        {/* Axis labels */}
        <text
          x={padL + innerW / 2}
          y={height - 6}
          textAnchor="middle"
          fontSize="11"
          fill="currentColor"
          opacity="0.7"
        >
          {xAxis === "vramMb" ? "Peak VRAM (MiB)" : "Step / Eval Latency (ms)"}
        </text>
        <text
          x={14}
          y={padT + innerH / 2}
          textAnchor="middle"
          fontSize="11"
          fill="currentColor"
          opacity="0.7"
          transform={`rotate(-90 14 ${padT + innerH / 2})`}
        >
          Val Loss (NLL)
        </text>

        {/* Pareto Frontier Polyline */}
        {frontierTrials.length >= 2 && (
          <polyline
            fill="none"
            stroke="#D97757"
            strokeWidth="2.2"
            strokeDasharray="6 4"
            points={frontierPolyline}
          />
        )}

        {/* Trial Scatter Points */}
        {trials.map((t) => {
          const xv = xAxis === "vramMb" ? t.vramMb : t.latencyMs;
          const cx = toX(xv);
          const cy = toY(t.valLoss);
          const optimal =
            xAxis === "vramMb" ? t.paretoOptimal : t.paretoOptimalLatency;
          const active = selectedTrialId === t.trialId;
          return (
            <g
              key={t.trialId}
              className="cursor-pointer"
              onClick={() => onSelectTrial(t)}
            >
              {active && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={11}
                  fill="#D97757"
                  fillOpacity="0.18"
                  stroke="#D97757"
                  strokeWidth="1.5"
                />
              )}
              <circle
                cx={cx}
                cy={cy}
                r={optimal ? 6 : 4.5}
                fill={optimal ? "#D97757" : "#9E9C94"}
                fillOpacity={optimal ? 1 : 0.55}
                stroke={optimal ? "#FFFFFF" : "none"}
                strokeWidth="1.5"
              />
              {optimal && (
                <text
                  x={cx + 8}
                  y={cy - 6}
                  fontSize="10"
                  fill="#D97757"
                  fontFamily="monospace"
                  fontWeight="600"
                >
                  r{t.rank}/{t.quant}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function SweepParetoPanel({
  onNotice,
  onError,
  onOpenArtifacts,
}: {
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
  onOpenArtifacts?: () => void;
}) {
  const [sweeps, setSweeps] = useState<SweepRecord[]>([]);
  const [maxTrials, setMaxTrials] = useState<number>(24);
  const [selectedSweepId, setSelectedSweepId] = useState<string | null>(null);
  const [selectedTrialId, setSelectedTrialId] = useState<string | null>(null);
  const [xAxis, setXAxis] = useState<"vramMb" | "latencyMs">("vramMb");
  const [loading, setLoading] = useState(false);
  const [launching, setLaunching] = useState(false);

  // Grid builder state
  const [name, setName] = useState("qwen3-pareto-grid");
  const [model, setModel] = useState("qwen3-1.7b");
  const [outDir, setOutDir] = useState("./sweeps/run1");
  const [sharedBase, setSharedBase] = useState(true);
  const [ranks, setRanks] = useState<number[]>([8, 16, 32]);
  const [lrs, setLrs] = useState<number[]>([1e-4, 3e-4]);
  const [batchSizes, setBatchSizes] = useState<number[]>([2]);
  const [quants, setQuants] = useState<string[]>(["q4", "q8"]);

  const totalGridTrials = ranks.length * lrs.length * batchSizes.length * quants.length;

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchTrainSweeps();
      setSweeps(res.sweeps);
      setMaxTrials(res.maxTrialsPerSweep);
      setSelectedSweepId((prev) => {
        if (prev && res.sweeps.some((s) => s.sweepId === prev)) return prev;
        return res.sweeps[0]?.sweepId ?? null;
      });
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [onError]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const activeSweep = useMemo(
    () => sweeps.find((s) => s.sweepId === selectedSweepId) ?? null,
    [sweeps, selectedSweepId],
  );

  const selectedTrial = useMemo(
    () => activeSweep?.trials.find((t) => t.trialId === selectedTrialId) ?? null,
    [activeSweep, selectedTrialId],
  );

  const toggleItem = <T,>(list: T[], val: T, setter: (next: T[]) => void) => {
    if (list.includes(val)) {
      if (list.length > 1) setter(list.filter((v) => v !== val));
    } else {
      setter([...list, val]);
    }
  };

  const handleLaunchSweep = async () => {
    if (totalGridTrials === 0 || totalGridTrials > maxTrials) {
      onError(`Sweep grid must contain 1..=${maxTrials} trials (currently ${totalGridTrials}).`);
      return;
    }
    setLaunching(true);
    onError(null);
    onNotice(null);
    try {
      const created = await createTrainSweep({
        name: name.trim() || undefined,
        model: model.trim(),
        outDir: outDir.trim(),
        ranks,
        learningRates: lrs,
        batchSizes,
        quants,
        sharedBase,
      });
      setSelectedSweepId(created.sweepId);
      setSelectedTrialId(created.bestTrialId ?? created.trials[0]?.trialId ?? null);
      onNotice(
        `Sweep ${created.name} completed (${created.totalTrials} trials, ${created.paretoFrontierIds.length} Pareto-optimal).`,
      );
      await refresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setLaunching(false);
    }
  };

  const handlePromoteTrial = async (trial: SweepTrial) => {
    onError(null);
    onNotice(null);
    try {
      const res = await promoteTrainArtifact({
        artifactDir: trial.artifactDir,
        name: `${activeSweep?.name ?? "sweep"}-${trial.trialId}`.slice(0, 60),
      });
      onNotice(`Promoted ${trial.trialId} as ${res.active.mountedModelId}.`);
    } catch (e) {
      onError(
        `${e instanceof Error ? e.message : String(e)} (Export/seal the trial artifact first if running in planning mode.)`,
      );
    }
  };

  return (
    <div className="w-full min-w-0 space-y-4">
      {/* Grid Builder Card */}
      <div className="w-full rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <SlidersHorizontal className="h-4 w-4 text-[#D97757]" />
              Single-GPU Shared-Base Hyperparameter Sweep &amp; Pareto Frontier
            </h2>
            <p className="mt-0.5 text-xs text-[#6B6A64] dark:text-[#9E9C94]">
              Explore LoRA rank, learning rate, batch size, and quantization while keeping one
              frozen base model resident in VRAM, then pick non-dominated Pareto trials.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <span
              className={`rounded-lg px-2.5 py-1 font-mono text-xs font-semibold ${
                totalGridTrials > maxTrials
                  ? "bg-red-500/15 text-red-700 dark:text-red-300"
                  : "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
              }`}
            >
              {totalGridTrials} / {maxTrials} trials
            </span>
            <button
              type="button"
              onClick={() => void refresh()}
              disabled={loading}
              className="inline-flex items-center gap-1 rounded-xl border border-black/10 px-3 py-1.5 text-xs font-medium hover:bg-black/5 disabled:opacity-50 dark:border-white/12"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-4">
          <label className="space-y-1 text-xs">
            <span className="text-[#7D7B74]">Sweep Name</span>
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
          </label>
          <label className="space-y-1 text-xs">
            <span className="text-[#7D7B74]">Shared Base Model</span>
            <input
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
          </label>
          <label className="space-y-1 text-xs">
            <span className="text-[#7D7B74]">Output Root</span>
            <input
              value={outDir}
              onChange={(e) => setOutDir(e.target.value)}
              className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
          </label>
          <div className="flex items-end justify-between gap-2">
            <label className="inline-flex items-center gap-2 text-xs text-[#141413] dark:text-[#F4F3EE]">
              <input
                type="checkbox"
                checked={sharedBase}
                onChange={(e) => setSharedBase(e.target.checked)}
                className="accent-[#D97757]"
              />
              Shared Frozen Base
            </label>
            <button
              type="button"
              disabled={launching || totalGridTrials > maxTrials}
              onClick={() => void handleLaunchSweep()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-4 py-2 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50"
            >
              {launching ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              Run Sweep
            </button>
          </div>
        </div>

        {/* Multi-select Parameter Chips */}
        <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
          <div className="space-y-1.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-2.5 text-xs dark:border-white/10 dark:bg-[#141413]">
            <div className="text-[11px] font-medium text-[#7D7B74]">LoRA Ranks</div>
            <div className="flex flex-wrap gap-1.5">
              {RANK_OPTIONS.map((r) => (
                <button
                  key={r}
                  type="button"
                  onClick={() => toggleItem(ranks, r, setRanks)}
                  className={`rounded-lg px-2 py-0.5 font-mono text-[11px] ${
                    ranks.includes(r)
                      ? "bg-[#D97757] text-white"
                      : "bg-white text-[#6B6A64] dark:bg-[#1A1917]"
                  }`}
                >
                  r={r}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-2.5 text-xs dark:border-white/10 dark:bg-[#141413]">
            <div className="text-[11px] font-medium text-[#7D7B74]">Learning Rates</div>
            <div className="flex flex-wrap gap-1.5">
              {LR_OPTIONS.map((lr) => (
                <button
                  key={lr}
                  type="button"
                  onClick={() => toggleItem(lrs, lr, setLrs)}
                  className={`rounded-lg px-2 py-0.5 font-mono text-[11px] ${
                    lrs.includes(lr)
                      ? "bg-[#D97757] text-white"
                      : "bg-white text-[#6B6A64] dark:bg-[#1A1917]"
                  }`}
                >
                  {lr.toExponential(0)}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-2.5 text-xs dark:border-white/10 dark:bg-[#141413]">
            <div className="text-[11px] font-medium text-[#7D7B74]">Micro-Batch Sizes</div>
            <div className="flex flex-wrap gap-1.5">
              {BATCH_OPTIONS.map((bs) => (
                <button
                  key={bs}
                  type="button"
                  onClick={() => toggleItem(batchSizes, bs, setBatchSizes)}
                  className={`rounded-lg px-2 py-0.5 font-mono text-[11px] ${
                    batchSizes.includes(bs)
                      ? "bg-[#D97757] text-white"
                      : "bg-white text-[#6B6A64] dark:bg-[#1A1917]"
                  }`}
                >
                  bs={bs}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-2.5 text-xs dark:border-white/10 dark:bg-[#141413]">
            <div className="text-[11px] font-medium text-[#7D7B74]">Base Quantization</div>
            <div className="flex flex-wrap gap-1.5">
              {QUANT_OPTIONS.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => toggleItem(quants, q, setQuants)}
                  className={`rounded-lg px-2 py-0.5 font-mono text-[11px] ${
                    quants.includes(q)
                      ? "bg-[#D97757] text-white"
                      : "bg-white text-[#6B6A64] dark:bg-[#1A1917]"
                  }`}
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Active Sweep Visualization & Trial Table */}
      {activeSweep && (
        <div className="w-full space-y-4 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={activeSweep.sweepId}
                onChange={(e) => {
                  setSelectedSweepId(e.target.value);
                  setSelectedTrialId(null);
                }}
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs font-semibold dark:border-white/12 dark:bg-[#141413]"
              >
                {sweeps.map((s) => (
                  <option key={s.sweepId} value={s.sweepId}>
                    {s.name} ({s.model} · {s.totalTrials} trials)
                  </option>
                ))}
              </select>
              {activeSweep.bestTrialId && (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-1 font-mono text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                  <Award className="h-3.5 w-3.5" />
                  Best: {activeSweep.bestTrialId} (loss {activeSweep.bestValLoss?.toFixed(4)})
                </span>
              )}
            </div>
            <div className="inline-flex rounded-xl border border-black/10 bg-[#FAF9F5] p-0.5 text-xs dark:border-white/12 dark:bg-[#141413]">
              <button
                type="button"
                onClick={() => setXAxis("vramMb")}
                className={`rounded-lg px-2.5 py-1 font-medium ${
                  xAxis === "vramMb" ? "bg-[#D97757] text-white" : "text-[#6B6A64]"
                }`}
              >
                Val Loss vs Peak VRAM
              </button>
              <button
                type="button"
                onClick={() => setXAxis("latencyMs")}
                className={`rounded-lg px-2.5 py-1 font-medium ${
                  xAxis === "latencyMs" ? "bg-[#D97757] text-white" : "text-[#6B6A64]"
                }`}
              >
                Val Loss vs Latency
              </button>
            </div>
          </div>

          <ParetoScatterSvg
            sweep={activeSweep}
            xAxis={xAxis}
            selectedTrialId={selectedTrialId}
            onSelectTrial={(t) => setSelectedTrialId(t.trialId)}
          />

          {selectedTrial && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#D97757]/30 bg-[#FFF8F5] p-3 text-xs dark:bg-[#231B17]">
              <div className="space-y-0.5">
                <div className="flex items-center gap-2 font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  <span>{selectedTrial.trialId}</span>
                  <span>
                    r={selectedTrial.rank} · lr={selectedTrial.lr.toExponential(1)} · bs=
                    {selectedTrial.batchSize} · {selectedTrial.quant}
                  </span>
                  {selectedTrial.paretoOptimal && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-[#D97757] px-2 py-0.5 text-[10px] text-white">
                      <Sparkles className="h-3 w-3" />
                      Pareto Optimal
                    </span>
                  )}
                </div>
                <div className="font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Val Loss {selectedTrial.valLoss.toFixed(4)} · Peak VRAM{" "}
                  {selectedTrial.vramMb.toFixed(0)} MiB · {selectedTrial.tokensPerSec.toFixed(0)}{" "}
                  tok/s · {selectedTrial.latencyMs.toFixed(1)} ms
                  {selectedTrial.dominatedBy ? ` · dominated by ${selectedTrial.dominatedBy}` : ""}
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => void handlePromoteTrial(selectedTrial)}
                  className="inline-flex items-center gap-1 rounded-lg bg-[#141413] px-3 py-1.5 font-semibold text-white hover:opacity-90 dark:bg-[#F4F3EE] dark:text-[#141413]"
                >
                  <Rocket className="h-3.5 w-3.5" />
                  Promote Trial
                </button>
                {onOpenArtifacts && (
                  <button
                    type="button"
                    onClick={onOpenArtifacts}
                    className="rounded-lg border border-black/10 px-3 py-1.5 font-medium hover:bg-black/5 dark:border-white/12"
                  >
                    Artifacts Registry
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Trial Table */}
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-black/8 text-[11px] uppercase tracking-wider text-[#7D7B74] dark:border-white/10">
                  <th className="py-2 pr-3">Trial</th>
                  <th className="py-2 pr-3">Config</th>
                  <th className="py-2 pr-3">Val Loss</th>
                  <th className="py-2 pr-3">Peak VRAM</th>
                  <th className="py-2 pr-3">Throughput</th>
                  <th className="py-2 pr-3">Latency</th>
                  <th className="py-2 pr-3">Pareto</th>
                  <th className="py-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-black/6 font-mono text-[11px] dark:divide-white/8">
                {activeSweep.trials.map((t) => (
                  <tr
                    key={t.trialId}
                    onClick={() => setSelectedTrialId(t.trialId)}
                    className={`cursor-pointer transition hover:bg-black/[0.02] dark:hover:bg-white/[0.03] ${
                      selectedTrialId === t.trialId ? "bg-[#FFF8F5] dark:bg-[#241B17]" : ""
                    }`}
                  >
                    <td className="py-2 pr-3 font-semibold">{t.trialId}</td>
                    <td className="py-2 pr-3">
                      r={t.rank} · lr={t.lr.toExponential(1)} · bs={t.batchSize} · {t.quant}
                    </td>
                    <td className="py-2 pr-3">{t.valLoss.toFixed(4)}</td>
                    <td className="py-2 pr-3">{t.vramMb.toFixed(0)} MiB</td>
                    <td className="py-2 pr-3">{t.tokensPerSec.toFixed(0)} tok/s</td>
                    <td className="py-2 pr-3">{t.latencyMs.toFixed(1)} ms</td>
                    <td className="py-2 pr-3">
                      {t.paretoOptimal ? (
                        <span className="rounded-full bg-[#D97757]/15 px-2 py-0.5 font-semibold text-[#D97757]">
                          frontier
                        </span>
                      ) : (
                        <span className="text-[#7D7B74]">
                          dom ({t.dominatedBy ?? "—"})
                        </span>
                      )}
                    </td>
                    <td className="py-2 text-right" onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        onClick={() => void handlePromoteTrial(t)}
                        className="rounded-lg border border-black/10 px-2 py-0.5 font-sans text-[11px] font-medium hover:bg-black/5 dark:border-white/12"
                      >
                        Promote
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
