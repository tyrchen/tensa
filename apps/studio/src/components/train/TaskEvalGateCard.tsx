import { useEffect, useRef, useState } from "react";
import { CheckCircle2, Download, Loader2, ShieldAlert, ShieldCheck } from "lucide-react";
import {
  exportFailedCurriculum,
  runTaskEvalGateApi,
  type BeforeAfterSample,
  type CurriculumExportReport,
  type TaskEvalGateReport,
} from "../../trainApi";

export function TaskEvalGateCard({
  comparisons,
  onError,
}: {
  comparisons: BeforeAfterSample[];
  onError: (msg: string | null) => void;
}) {
  const [verifier, setVerifier] = useState("json");
  const [minPassRatePct, setMinPassRatePct] = useState("70");
  const [maxRegressions, setMaxRegressions] = useState("0");
  const [suitePath, setSuitePath] = useState("");
  const [busy, setBusy] = useState(false);
  const [exportBusy, setExportBusy] = useState(false);
  const [curriculumOut, setCurriculumOut] = useState("./next_curriculum.jsonl");
  const [curriculumReport, setCurriculumReport] = useState<CurriculumExportReport | null>(null);
  const [report, setReport] = useState<TaskEvalGateReport | null>(null);
  const reqIdRef = useRef(0);
  const exportReqIdRef = useRef(0);

  useEffect(() => {
    reqIdRef.current += 1;
    exportReqIdRef.current += 1;
    setReport(null);
    setCurriculumReport(null);
    setBusy(false);
    setExportBusy(false);
  }, [comparisons]);

  const handleRunGate = async () => {
    if (!suitePath.trim() && comparisons.length === 0) {
      onError("Provide a JSONL eval suite path or run on a job with held-out comparison samples.");
      return;
    }
    const reqId = ++reqIdRef.current;
    onError(null);
    setBusy(true);
    try {
      const minRateNum = Number(minPassRatePct);
      const minPassRate = Math.min(
        1.0,
        Math.max(0.0, (Number.isFinite(minRateNum) ? minRateNum : 70) / 100),
      );
      const maxRegNum = Math.max(0, Math.floor(Number(maxRegressions) || 0));
      const res = await runTaskEvalGateApi({
        ...(suitePath.trim()
          ? { suitePath: suitePath.trim() }
          : {
              cases: comparisons.map((c, idx) => ({
                id: `heldout-${idx + 1}`,
                prompt: c.prompt,
                expected: c.expected,
                baseOutput: c.baseOutput,
                candidateOutput: c.tunedOutput,
              })),
            }),
        config: {
          defaultVerifier: verifier.trim() || "exact",
          minPassRate,
          maxRegressions: maxRegNum,
        },
      });
      if (reqId !== reqIdRef.current) return;
      setReport(res);
      setCurriculumReport(null);
    } catch (e) {
      if (reqId !== reqIdRef.current) return;
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === reqIdRef.current) setBusy(false);
    }
  };

  const handleExportCurriculum = async () => {
    const trimmedSuite = suitePath.trim();
    if (!trimmedSuite && comparisons.length === 0) {
      onError("Provide a JSONL eval suite path or held-out comparison samples.");
      return;
    }
    const reqId = ++exportReqIdRef.current;
    onError(null);
    setExportBusy(true);
    try {
      const res = await exportFailedCurriculum({
        ...(trimmedSuite
          ? { suitePath: trimmedSuite }
          : {
              cases: comparisons.map((c, idx) => ({
                id: `heldout-${idx + 1}`,
                prompt: c.prompt,
                expected: c.expected,
                baseOutput: c.baseOutput,
                candidateOutput: c.tunedOutput,
              })),
            }),
        config: { defaultVerifier: verifier.trim() || "exact" },
        outPath: curriculumOut.trim() || "./next_curriculum.jsonl",
      });
      if (reqId !== exportReqIdRef.current) return;
      setCurriculumReport(res);
    } catch (e) {
      if (reqId !== exportReqIdRef.current) return;
      setCurriculumReport(null);
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === exportReqIdRef.current) setExportBusy(false);
    }
  };

  return (
    <div className="space-y-3 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-semibold text-[#141413] dark:text-[#F4F3EE]">
          <ShieldCheck className="h-4 w-4 text-[#D97757]" />
          Task-Level Deterministic Eval &amp; Regression Gate
        </div>
        <span className="font-mono text-[10px] text-[#7D7B74]">POST /v1/train/eval-gate</span>
      </div>

      <div className="flex flex-wrap items-end gap-2">
        <label className="flex flex-col gap-1">
          <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Verifier Rule</span>
          <input
            value={verifier}
            onChange={(e) => setVerifier(e.target.value)}
            placeholder="json | exact | contains | regex:... | numeric-tol:0.01 | wer:0.15"
            className="w-56 rounded-lg border border-black/10 bg-white px-2.5 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Min Pass (%)</span>
          <input
            type="number"
            min={0}
            max={100}
            value={minPassRatePct}
            onChange={(e) => setMinPassRatePct(e.target.value)}
            className="w-20 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Max Regressions</span>
          <input
            type="number"
            min={0}
            max={100}
            value={maxRegressions}
            onChange={(e) => setMaxRegressions(e.target.value)}
            className="w-20 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
          />
        </label>
        <label className="min-w-[180px] flex-1 flex-col gap-1 flex">
          <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
            Optional Suite JSONL (blank = score held-out samples)
          </span>
          <input
            value={suitePath}
            onChange={(e) => setSuitePath(e.target.value)}
            placeholder="optional: ./eval_suite.jsonl"
            className="rounded-lg border border-black/10 bg-white px-2.5 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
          />
        </label>
        <button
          type="button"
          disabled={busy}
          onClick={() => void handleRunGate()}
          className="inline-flex items-center gap-1.5 rounded-xl bg-[#141413] px-3.5 py-1.5 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50 dark:bg-[#F4F3EE] dark:text-[#141413]"
        >
          {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <CheckCircle2 className="h-3.5 w-3.5" />}
          Run Eval Gate
        </button>
      </div>

      {report && (
        <div
          className={`space-y-2 rounded-xl border p-2.5 ${
            report.gatePassed
              ? "border-emerald-500/35 bg-emerald-500/[0.05]"
              : "border-red-500/35 bg-red-500/[0.05]"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
              {report.gatePassed ? (
                <span className="inline-flex items-center gap-1 font-semibold text-emerald-700 dark:text-emerald-300">
                  <ShieldCheck className="h-4 w-4" />
                  GATE PASSED
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 font-semibold text-red-700 dark:text-red-300">
                  <ShieldAlert className="h-4 w-4" />
                  GATE BLOCKED
                </span>
              )}
              <span>
                Base {(report.basePassRate * 100).toFixed(1)}% → Candidate{" "}
                <strong>{(report.candidatePassRate * 100).toFixed(1)}%</strong> (
                {report.deltaPp >= 0 ? "+" : ""}
                {report.deltaPp.toFixed(1)} pp)
              </span>
              <span className="text-emerald-700 dark:text-emerald-300">
                +{report.improved} improved
              </span>
              <span className={report.regressed > 0 ? "font-semibold text-red-600" : "text-[#7D7B74]"}>
                {report.regressed} regressed
              </span>
            </div>
            <span className="font-mono text-[10px] text-[#7D7B74]">
              {report.totalCases} cases · leakage={report.leakageCount}
            </span>
          </div>
          {report.gateReasons.length > 0 && (
            <div className="space-y-0.5 text-[11px] text-red-700 dark:text-red-300">
              {report.gateReasons.map((r, i) => (
                <div key={i}>• {r}</div>
              ))}
            </div>
          )}
          {(comparisons.length > 0 || suitePath.trim().length > 0) &&
            report.regressed + report.bothFail > 0 && (
            <div className="flex flex-wrap items-center gap-2 border-t border-black/8 pt-2 dark:border-white/10">
              <input
                value={curriculumOut}
                onChange={(e) => setCurriculumOut(e.target.value)}
                placeholder="./next_curriculum.jsonl"
                className="flex-1 rounded-lg border border-black/10 bg-white px-2.5 py-1 font-mono text-[11px] dark:border-white/12 dark:bg-[#1A1917]"
              />
              <button
                type="button"
                disabled={exportBusy}
                onClick={() => void handleExportCurriculum()}
                className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#C96848] disabled:opacity-50"
              >
                {exportBusy ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Download className="h-3 w-3" />
                )}
                Export {report.regressed + report.bothFail} Hard Cases
              </button>
            </div>
          )}
          {curriculumReport && (
            <div className="rounded-lg bg-emerald-500/10 px-2.5 py-1.5 font-mono text-[11px] text-emerald-700 dark:text-emerald-300">
              Exported {curriculumReport.exportedCases} hard cases ({curriculumReport.regressedCases}{" "}
              regressed, {curriculumReport.hardFailCases} hard-fail) → {curriculumReport.outPath}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
