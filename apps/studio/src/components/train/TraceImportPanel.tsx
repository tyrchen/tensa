import { useState } from "react";
import { ArrowRight, CheckCircle2, FileSearch, Loader2, ShieldAlert } from "lucide-react";
import { importProductionTraces, type TraceImportResponse } from "../../trainApi";

export function TraceImportPanel({
  onImported,
  onError,
  onNotice,
}: {
  onImported: (trainPath: string, evalPath: string, report: TraceImportResponse) => void;
  onError: (msg: string | null) => void;
  onNotice: (msg: string | null) => void;
}) {
  const [inputPath, setInputPath] = useState("./logs/serve_traces.jsonl");
  const [outDir, setOutDir] = useState("./datasets/from_traces");
  const [minRating, setMinRating] = useState("4");
  const [maxLatencyMs, setMaxLatencyMs] = useState("");
  const [evalPct, setEvalPct] = useState("10");
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<TraceImportResponse | null>(null);

  const handleImport = async () => {
    if (!inputPath.trim() || !outDir.trim()) return;
    onError(null);
    onNotice(null);
    setBusy(true);
    try {
      const parsedMin = minRating.trim() ? Number(minRating) : undefined;
      const parsedMaxLat = maxLatencyMs.trim() ? Number(maxLatencyMs) : undefined;
      const rawEval = Number(evalPct);
      const parsedEval = Math.min(
        0.5,
        Math.max(0.0, (evalPct.trim() !== "" && Number.isFinite(rawEval) ? rawEval : 10) / 100),
      );
      const res = await importProductionTraces({
        inputPath: inputPath.trim(),
        outDir: outDir.trim(),
        config: {
          ...(parsedMin !== undefined && Number.isFinite(parsedMin) ? { minRating: parsedMin } : {}),
          ...(parsedMaxLat !== undefined && Number.isFinite(parsedMaxLat)
            ? { maxLatencyMs: parsedMaxLat }
            : {}),
          evalFraction: parsedEval,
        },
      });
      setReport(res);
      onNotice(
        `Imported ${res.trainExamples} train + ${res.evalExamples} zero-leakage eval examples (${res.rejectedSecrets} secrets blocked, ${res.deduplicated} duplicates removed).`,
      );
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-2.5 rounded-xl border border-emerald-500/25 bg-emerald-500/[0.04] p-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-semibold text-[#141413] dark:text-[#F4F3EE]">
          <FileSearch className="h-3.5 w-3.5 text-emerald-600" />
          Import Production Traces (OpenAI / <code className="font-mono">tensa serve</code> JSONL)
        </div>
        <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
          Auto Secret Scrubbing · Zero-Leakage Split
        </span>
      </div>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <label className="flex flex-col gap-1">
          <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
            Trace JSONL Log Path
          </span>
          <input
            value={inputPath}
            onChange={(e) => setInputPath(e.target.value)}
            placeholder="./logs/serve_traces.jsonl"
            className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-emerald-600 dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
            Output Clean Dataset Directory
          </span>
          <input
            value={outDir}
            onChange={(e) => setOutDir(e.target.value)}
            placeholder="./datasets/from_traces"
            className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-emerald-600 dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
          />
        </label>
      </div>

      <div className="flex flex-wrap items-end gap-2">
        <label className="flex flex-col gap-1">
          <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Min Rating</span>
          <input
            type="number"
            step="0.5"
            value={minRating}
            onChange={(e) => setMinRating(e.target.value)}
            placeholder="4.0"
            className="w-20 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Max Latency (ms)</span>
          <input
            type="number"
            value={maxLatencyMs}
            onChange={(e) => setMaxLatencyMs(e.target.value)}
            placeholder="optional"
            className="w-24 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Eval Holdout (%)</span>
          <input
            type="number"
            min={0}
            max={50}
            value={evalPct}
            onChange={(e) => setEvalPct(e.target.value)}
            className="w-20 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
          />
        </label>
        <button
          type="button"
          disabled={busy || !inputPath.trim() || !outDir.trim()}
          onClick={() => void handleImport()}
          className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-emerald-700 disabled:opacity-50"
        >
          {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileSearch className="h-3.5 w-3.5" />}
          {busy ? "Sanitizing Traces..." : "Import & Sanitize"}
        </button>
      </div>

      {report && (
        <div className="space-y-2 rounded-xl border border-emerald-500/30 bg-white p-2.5 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
              <span className="inline-flex items-center gap-1 font-semibold text-emerald-700 dark:text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5" />
                {report.trainExamples} train · {report.evalExamples} eval
              </span>
              <span className="text-[#6B6A64] dark:text-[#9E9C94]">
                ({report.totalLines} scanned · {report.deduplicated} dedup ·{" "}
                {report.filteredQuality} filtered)
              </span>
              {report.rejectedSecrets > 0 && (
                <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                  <ShieldAlert className="h-3 w-3" />
                  {report.rejectedSecrets} secrets scrubbed
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={() => onImported(report.trainPath, report.evalPath, report)}
              className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#C96848]"
            >
              Use Clean Dataset
              <ArrowRight className="h-3 w-3" />
            </button>
          </div>
          <div className="grid grid-cols-1 gap-1 font-mono text-[10px] text-[#6B6A64] sm:grid-cols-2 dark:text-[#9E9C94]">
            <div className="truncate">Train: {report.trainPath}</div>
            <div className="truncate">Eval: {report.evalPath}</div>
          </div>
        </div>
      )}
    </div>
  );
}
