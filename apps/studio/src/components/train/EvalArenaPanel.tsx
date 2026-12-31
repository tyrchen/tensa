import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowLeftRight,
  Database,
  Loader2,
  Play,
  RefreshCw,
  ThumbsUp,
  Trophy,
} from "lucide-react";
import {
  castArenaVote,
  createArenaRun,
  exportArenaDpoSnapshot,
  fetchArenaRun,
  fetchArenaRuns,
  type ArenaCaseInput,
  type ArenaRunListItem,
  type ArenaRunRecord,
  type DiffSegment,
  type VoteWinner,
} from "../../studioPhase4Api";

const SAMPLE_CASES: ArenaCaseInput[] = [
  {
    caseId: "case-json-billing",
    prompt: "Return JSON classification for: 'Charged twice on invoice #4421'",
    expected: '{"category":"billing","priority":"high","action":"refund_review"}',
    baseline: {
      output: 'The invoice looks like a billing issue. {"category":"billing","priority":"medium"}',
      score: 0.62,
      latencyMs: 142,
      tokensPerSec: 84,
    },
    candidates: {
      "qwen4-lora-v2": {
        output: '{"category":"billing","priority":"high","action":"refund_review"}',
        score: 0.98,
        latencyMs: 121,
        tokensPerSec: 96,
      },
      "qwen4-qat4-v1": {
        output: '{"category":"billing","priority":"high"}',
        score: 0.85,
        latencyMs: 88,
        tokensPerSec: 132,
      },
    },
  },
  {
    caseId: "case-sql-guard",
    prompt: "Write a parameterized SQL query to fetch active subscriptions for user_id.",
    expected: "SELECT id, plan FROM subscriptions WHERE user_id = $1 AND status = 'active';",
    baseline: {
      output: "SELECT id, plan FROM subscriptions WHERE user_id = $1 AND status = 'active';",
      score: 0.94,
      latencyMs: 118,
      tokensPerSec: 91,
    },
    candidates: {
      "qwen4-lora-v2": {
        output: "SELECT id, plan FROM subscriptions WHERE user_id = $1 AND status = 'active';",
        score: 0.94,
        latencyMs: 112,
        tokensPerSec: 95,
      },
      "qwen4-qat4-v1": {
        output: "SELECT * FROM subscriptions WHERE user_id = '" + "{id}" + "';",
        score: 0.45,
        latencyMs: 81,
        tokensPerSec: 138,
      },
    },
  },
];

function DiffHighlighter({ segments }: { segments: DiffSegment[] }) {
  if (segments.length === 0) {
    return <span className="text-[#7D7B74]">(identical)</span>;
  }
  return (
    <div className="flex flex-wrap gap-1 font-mono text-[11px] leading-relaxed">
      {segments.map((seg, idx) => (
        <span
          key={`${seg.kind}-${idx}`}
          className={
            seg.kind === "added"
              ? "rounded bg-emerald-500/20 px-1 text-emerald-800 dark:text-emerald-200"
              : seg.kind === "removed"
                ? "rounded bg-red-500/20 px-1 text-red-800 line-through dark:text-red-200"
                : "text-[#141413] dark:text-[#F4F3EE]"
          }
        >
          {seg.text}
        </span>
      ))}
    </div>
  );
}

export function EvalArenaPanel({
  onNotice,
  onError,
}: {
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
}) {
  const [runs, setRuns] = useState<ArenaRunListItem[]>([]);
  const [selectedRun, setSelectedRun] = useState<ArenaRunRecord | null>(null);
  const [loading, setLoading] = useState(false);

  // Builder form state
  const [runName, setRunName] = useState("qwen4-lora-vs-qat4-eval");
  const [baselineModel, setBaselineModel] = useState("qwen4-base");
  const [candidatesText, setCandidatesText] = useState("qwen4-lora-v2, qwen4-qat4-v1");
  const [regressionThreshold, setRegressionThreshold] = useState("0.05");
  const [casesJson, setCasesJson] = useState(() => JSON.stringify(SAMPLE_CASES, null, 2));
  const [creating, setCreating] = useState(false);

  // Viewer controls
  const [activeCandidate, setActiveCandidate] = useState<string>("");
  const [regressionsOnly, setRegressionsOnly] = useState(false);
  const [feedVoteToDpo, setFeedVoteToDpo] = useState(true);
  const [votingKey, setVotingKey] = useState<string | null>(null);
  const [exportingDpo, setExportingDpo] = useState(false);

  const loadRuns = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchArenaRuns();
      setRuns(res.runs);
      if (res.runs.length > 0 && !selectedRun) {
        const detail = await fetchArenaRun(res.runs[0].runId);
        setSelectedRun(detail);
        setActiveCandidate(detail.candidateModels[0] ?? "");
      }
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [onError, selectedRun]);

  useEffect(() => {
    void loadRuns();
  }, [loadRuns]);

  const handleSelectRun = async (runId: string) => {
    setLoading(true);
    onError(null);
    try {
      const detail = await fetchArenaRun(runId);
      setSelectedRun(detail);
      setActiveCandidate(detail.candidateModels[0] ?? "");
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const handleCreateRun = async () => {
    setCreating(true);
    onError(null);
    onNotice(null);
    try {
      const candidateModels = candidatesText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const parsedCases = JSON.parse(casesJson) as ArenaCaseInput[];
      const thresh = Number(regressionThreshold);
      const created = await createArenaRun({
        name: runName.trim(),
        baselineModel: baselineModel.trim(),
        candidateModels,
        cases: parsedCases,
        regressionThreshold: Number.isFinite(thresh) ? thresh : 0.05,
      });
      setSelectedRun(created);
      setActiveCandidate(created.candidateModels[0] ?? "");
      onNotice(
        `Arena run ${created.runId} evaluated ${created.cases.length} cases across ${created.candidateModels.length} candidate(s).`,
      );
      const list = await fetchArenaRuns();
      setRuns(list.runs);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setCreating(false);
    }
  };

  const handleVote = async (caseId: string, candidateModel: string, winner: VoteWinner) => {
    if (!selectedRun) return;
    const key = `${caseId}:${candidateModel}`;
    setVotingKey(key);
    onError(null);
    onNotice(null);
    try {
      const res = await castArenaVote(selectedRun.runId, {
        caseId,
        candidateModel,
        winner,
        exportToFlywheelDpo: feedVoteToDpo,
      });
      const updated = await fetchArenaRun(selectedRun.runId);
      setSelectedRun(updated);
      onNotice(
        res.vote.exportedSampleId
          ? `Recorded vote (${winner}) and exported DPO preference pair ${res.vote.exportedSampleId} to Flywheel.`
          : `Recorded human preference vote (${winner}) for ${caseId}.`,
      );
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setVotingKey(null);
    }
  };

  const handleExportDpo = async () => {
    if (!selectedRun) return;
    setExportingDpo(true);
    onError(null);
    onNotice(null);
    try {
      const res = await exportArenaDpoSnapshot(selectedRun.runId, {
        includeScoredPairs: selectedRun.votes.length === 0,
      });
      onNotice(
        `Exported DPO snapshot ${res.snapshot.id} (${res.snapshot.recordCount} preference pairs, SHA-256 ${res.snapshot.sha256Digest.slice(0, 12)}…) into Flywheel.`,
      );
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setExportingDpo(false);
    }
  };

  const visibleCases = useMemo(() => {
    if (!selectedRun) return [];
    if (!regressionsOnly) return selectedRun.cases;
    return selectedRun.cases.filter((c) =>
      c.comparisons.some(
        (cmp) =>
          (!activeCandidate || cmp.candidateModel === activeCandidate) && cmp.isRegression,
      ),
    );
  }, [activeCandidate, regressionsOnly, selectedRun]);

  return (
    <div className="w-full min-w-0 space-y-5">
      {/* Top Grid: Run Builder + Saved Arena Runs */}
      <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-7 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <ArrowLeftRight className="h-4 w-4 text-[#D97757]" />
              Multi-Model Eval Diff &amp; Arena Runner
            </h2>
            <span className="font-mono text-[10px] text-[#7D7B74]">POST /v1/studio/arena/runs</span>
          </div>

          <div className="grid grid-cols-1 gap-2 text-xs sm:grid-cols-4">
            <input
              value={runName}
              onChange={(e) => setRunName(e.target.value)}
              placeholder="Run name"
              className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs sm:col-span-2 dark:border-white/12 dark:bg-[#141413]"
            />
            <input
              value={baselineModel}
              onChange={(e) => setBaselineModel(e.target.value)}
              placeholder="Baseline model"
              className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
            <input
              value={regressionThreshold}
              onChange={(e) => setRegressionThreshold(e.target.value)}
              placeholder="Regr threshold (0.05)"
              className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
          </div>

          <input
            value={candidatesText}
            onChange={(e) => setCandidatesText(e.target.value)}
            placeholder="Candidate models (comma-separated, 1..4)"
            className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
          />

          <textarea
            rows={6}
            value={casesJson}
            onChange={(e) => setCasesJson(e.target.value)}
            aria-label="Arena evaluation cases JSON"
            className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] p-2.5 font-mono text-[11px] dark:border-white/12 dark:bg-[#141413]"
          />

          <div className="flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setCasesJson(JSON.stringify(SAMPLE_CASES, null, 2))}
              className="rounded-xl border border-black/10 px-3 py-1.5 text-xs font-medium text-[#6B6A64] hover:text-[#141413] dark:border-white/12 dark:text-[#9E9C94]"
            >
              Load Sample Eval Suite
            </button>
            <button
              type="button"
              disabled={creating || !runName.trim() || !baselineModel.trim()}
              onClick={() => void handleCreateRun()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[#C66545] disabled:opacity-50"
            >
              {creating ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Run Side-by-Side Comparison
            </button>
          </div>
        </div>

        {/* Saved Runs List */}
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <Trophy className="h-4 w-4 text-emerald-600" />
              Persisted Arena Runs ({runs.length})
            </h2>
            <button
              type="button"
              onClick={() => void loadRuns()}
              disabled={loading}
              className="rounded-lg border border-black/10 p-1.5 dark:border-white/12"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            </button>
          </div>
          <div className="max-h-64 space-y-2 overflow-y-auto">
            {runs.length === 0 ? (
              <div className="rounded-xl border border-dashed border-black/10 p-6 text-center text-xs text-[#7D7B74] dark:border-white/10">
                No arena runs yet. Execute a multi-model comparison on the left.
              </div>
            ) : (
              runs.map((r) => (
                <button
                  key={r.runId}
                  type="button"
                  onClick={() => void handleSelectRun(r.runId)}
                  className={`flex w-full flex-col gap-1 rounded-xl border p-3 text-left text-xs transition ${
                    selectedRun?.runId === r.runId
                      ? "border-[#D97757] bg-[#D97757]/8"
                      : "border-black/8 bg-[#FAF9F5] hover:border-black/20 dark:border-white/10 dark:bg-[#141413]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-semibold text-[#141413] dark:text-[#F4F3EE]">
                      {r.name}
                    </span>
                    <span className="font-mono text-[10px] text-[#7D7B74]">
                      {r.caseCount} cases · {r.voteCount} votes
                    </span>
                  </div>
                  <div className="truncate font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                    {r.baselineModel} vs {r.candidateModels.join(", ")}
                  </div>
                </button>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Selected Run Scoreboard + Side-by-Side Diff Viewer */}
      {selectedRun && (
        <div className="w-full min-w-0 space-y-4 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                {selectedRun.name} ·{" "}
                <span className="font-mono text-xs text-[#7D7B74]">
                  baseline: {selectedRun.baselineModel}
                </span>
              </h3>
              <p className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                Regression threshold: ≥ {(selectedRun.regressionThreshold * 100).toFixed(0)}% score
                drop vs baseline
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <label className="inline-flex items-center gap-1.5 rounded-lg border border-black/10 px-2.5 py-1 dark:border-white/12">
                <input
                  type="checkbox"
                  checked={regressionsOnly}
                  onChange={(e) => setRegressionsOnly(e.target.checked)}
                  className="accent-[#D97757]"
                />
                Regressions Only
              </label>
              <label className="inline-flex items-center gap-1.5 rounded-lg border border-black/10 px-2.5 py-1 dark:border-white/12">
                <input
                  type="checkbox"
                  checked={feedVoteToDpo}
                  onChange={(e) => setFeedVoteToDpo(e.target.checked)}
                  className="accent-[#D97757]"
                />
                Votes → Flywheel DPO
              </label>
              <button
                type="button"
                disabled={exportingDpo}
                onClick={() => void handleExportDpo()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
              >
                {exportingDpo ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Database className="h-3.5 w-3.5" />
                )}
                Export DPO Snapshot
              </button>
            </div>
          </div>

          {/* Per-Candidate Win/Tie/Loss Scoreboard */}
          <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
            {selectedRun.summaries.map((sum) => {
              const selected = activeCandidate === sum.candidateModel;
              return (
                <button
                  key={sum.candidateModel}
                  type="button"
                  onClick={() => setActiveCandidate(sum.candidateModel)}
                  className={`flex flex-col gap-2 rounded-xl border p-3 text-left transition ${
                    selected
                      ? "border-[#D97757] bg-[#D97757]/[0.06]"
                      : "border-black/8 bg-[#FAF9F5] dark:border-white/10 dark:bg-[#141413]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                      {sum.candidateModel}
                    </span>
                    {sum.regressionCount > 0 && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-red-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-red-700 dark:text-red-300">
                        <AlertTriangle className="h-3 w-3" />
                        {sum.regressionCount} regr
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2 font-mono text-[11px]">
                    <span className="text-emerald-600">W {sum.wins}</span>
                    <span className="text-[#7D7B74]">T {sum.ties}</span>
                    <span className="text-red-600">L {sum.losses}</span>
                    <span className="ml-auto font-semibold">
                      {(sum.winRate * 100).toFixed(0)}% win
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-1 border-t border-black/6 pt-1.5 font-mono text-[10px] text-[#6B6A64] dark:border-white/8 dark:text-[#9E9C94]">
                    <span>
                      score {sum.avgScoreDelta >= 0 ? "+" : ""}
                      {(sum.avgScoreDelta * 100).toFixed(1)}%
                    </span>
                    <span>
                      lat {sum.avgLatencyDeltaMs >= 0 ? "+" : ""}
                      {sum.avgLatencyDeltaMs.toFixed(0)}ms
                    </span>
                    <span>
                      tok/s {sum.avgTokPerSecDelta >= 0 ? "+" : ""}
                      {sum.avgTokPerSecDelta.toFixed(0)}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>

          {/* Side-by-Side Per-Case Diff Cards */}
          <div className="space-y-3">
            {visibleCases.length === 0 ? (
              <div className="rounded-xl border border-dashed border-black/10 p-6 text-center text-xs text-[#7D7B74] dark:border-white/10">
                No cases match the current regression filter.
              </div>
            ) : (
              visibleCases.map((c) => {
                const cmp =
                  c.comparisons.find((x) => x.candidateModel === activeCandidate) ??
                  c.comparisons[0];
                if (!cmp) return null;
                const existingVote = selectedRun.votes.find(
                  (v) => v.caseId === c.caseId && v.candidateModel === cmp.candidateModel,
                );
                const key = `${c.caseId}:${cmp.candidateModel}`;
                return (
                  <div
                    key={c.caseId}
                    className={`space-y-3 rounded-xl border p-3.5 text-xs ${
                      cmp.isRegression
                        ? "border-red-500/40 bg-red-500/[0.03]"
                        : "border-black/8 bg-[#FAF9F5] dark:border-white/10 dark:bg-[#141413]"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-[11px] font-semibold">{c.caseId}</span>
                        <span
                          className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                            cmp.outcome === "win"
                              ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                              : cmp.outcome === "loss"
                                ? "bg-red-500/15 text-red-700 dark:text-red-300"
                                : "bg-black/8 text-[#6B6A64] dark:bg-white/10"
                          }`}
                        >
                          {cmp.outcome}
                        </span>
                        {cmp.isRegression && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-red-600 px-2 py-0.5 text-[10px] font-semibold text-white">
                            <AlertTriangle className="h-3 w-3" />
                            REGRESSION ({(cmp.scoreDelta * 100).toFixed(1)}%)
                          </span>
                        )}
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-[11px] text-[#7D7B74]">Human Vote:</span>
                        {(["baseline", "tie", "candidate"] as const).map((w) => (
                          <button
                            key={w}
                            type="button"
                            disabled={votingKey === key}
                            onClick={() => void handleVote(c.caseId, cmp.candidateModel, w)}
                            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium transition ${
                              existingVote?.winner === w
                                ? "bg-[#D97757] text-white"
                                : "border border-black/10 bg-white text-[#141413] hover:bg-black/5 dark:border-white/12 dark:bg-[#1A1917] dark:text-[#F4F3EE]"
                            }`}
                          >
                            <ThumbsUp className="h-3 w-3" />
                            {w}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="font-medium text-[#141413] dark:text-[#F4F3EE]">
                      Prompt: {c.prompt}
                    </div>

                    <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
                      <div className="rounded-lg border border-black/8 bg-white p-2.5 dark:border-white/10 dark:bg-[#1A1917]">
                        <div className="mb-1 flex items-center justify-between text-[10px] font-semibold uppercase text-[#7D7B74]">
                          <span>Baseline ({selectedRun.baselineModel})</span>
                          <span className="font-mono">
                            {c.baseline.score.toFixed(2)} · {c.baseline.latencyMs.toFixed(0)}ms ·{" "}
                            {c.baseline.tokensPerSec.toFixed(0)} tok/s
                          </span>
                        </div>
                        <div className="break-words font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                          {c.baseline.output}
                        </div>
                      </div>
                      <div className="rounded-lg border border-black/8 bg-white p-2.5 dark:border-white/10 dark:bg-[#1A1917]">
                        <div className="mb-1 flex items-center justify-between text-[10px] font-semibold uppercase text-[#D97757]">
                          <span>Candidate ({cmp.candidateModel})</span>
                          <span className="font-mono">
                            {cmp.metrics.score.toFixed(2)} · {cmp.metrics.latencyMs.toFixed(0)}ms ·{" "}
                            {cmp.metrics.tokensPerSec.toFixed(0)} tok/s
                          </span>
                        </div>
                        <div className="break-words font-mono text-[11px] text-[#141413] dark:text-[#F4F3EE]">
                          {cmp.metrics.output}
                        </div>
                      </div>
                      <div className="rounded-lg border border-black/8 bg-white p-2.5 dark:border-white/10 dark:bg-[#1A1917]">
                        <div className="mb-1 text-[10px] font-semibold uppercase text-[#7D7B74]">
                          Word-Level Diff (Removed / Added)
                        </div>
                        <DiffHighlighter segments={cmp.diff} />
                      </div>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      )}
    </div>
  );
}
