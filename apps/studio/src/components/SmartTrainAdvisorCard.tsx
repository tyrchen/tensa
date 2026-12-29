import { CheckCircle2, Cloud, Cpu, FileCheck2, ShieldAlert, Sparkles } from "lucide-react";
import { useState } from "react";
import {
  fetchSmartTrainPlan,
  importProductionTraces,
  verifyTrainArtifact,
  type ArtifactVerifyResponse,
  type SmartPlanResponse,
  type TraceImportResponse,
} from "../trainApi";

/**
 * Full-width control-plane card integrating the Smart Method Advisor (QLoRA / Full-FT / QAT /
 * 1 MiB Distill / Cloud Auto-Offload), Production Trace Importer, and tensa.artifact/1 Verifier.
 */
export function SmartTrainAdvisorCard() {
  const [numExamples, setNumExamples] = useState(1000);
  const [modelParamsB, setModelParamsB] = useState(1.7);
  const [localVramGib, setLocalVramGib] = useState(32);
  const [deployment, setDeployment] = useState<"cloud_bf16" | "adapter" | "edge_q4" | "edge_q8">(
    "edge_q4",
  );
  const [hasTeacher, setHasTeacher] = useState(false);
  const [plan, setPlan] = useState<SmartPlanResponse | null>(null);
  const [planErr, setPlanErr] = useState<string | null>(null);

  const [traceIn, setTraceIn] = useState("");
  const [traceOut, setTraceOut] = useState("./clean_traces");
  const [traceRes, setTraceRes] = useState<TraceImportResponse | null>(null);
  const [traceErr, setTraceErr] = useState<string | null>(null);

  const [artifactDir, setArtifactDir] = useState("");
  const [modelDir, setModelDir] = useState("");
  const [verifyRes, setVerifyRes] = useState<ArtifactVerifyResponse | null>(null);
  const [verifyErr, setVerifyErr] = useState<string | null>(null);

  async function onPlan() {
    setPlanErr(null);
    setPlan(null);
    try {
      const res = await fetchSmartTrainPlan({
        datasetKind: "sft",
        numExamples,
        modelParams: Math.round(modelParamsB * 1_000_000_000),
        localVramGib,
        deployment,
        hasOnlineTeacher: hasTeacher,
        compute: "auto",
      });
      setPlan(res);
    } catch (e) {
      setPlanErr(e instanceof Error ? e.message : String(e));
    }
  }

  async function onImportTraces() {
    setTraceErr(null);
    setTraceRes(null);
    try {
      const res = await importProductionTraces({
        inputPath: traceIn.trim(),
        outDir: traceOut.trim(),
        config: { evalFraction: 0.1 },
      });
      setTraceRes(res);
    } catch (e) {
      setTraceErr(e instanceof Error ? e.message : String(e));
    }
  }

  async function onVerifyArtifact() {
    setVerifyErr(null);
    setVerifyRes(null);
    try {
      const res = await verifyTrainArtifact({
        artifactDir: artifactDir.trim(),
        modelDir: modelDir.trim() || undefined,
        strict: true,
      });
      setVerifyRes(res);
    } catch (e) {
      setVerifyErr(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <section className="w-full rounded-2xl border border-black/10 bg-white p-4 shadow-sm dark:border-white/10 dark:bg-[#171715]">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-amber-500" />
          <h3 className="text-sm font-semibold">
            Smart Single-GPU Advisor, Trace Import &amp; tensa.artifact/1 Guard
          </h3>
        </div>
        <a
          href="/v1/train/openapi.json"
          target="_blank"
          rel="noreferrer"
          className="text-xs text-[#6B6A63] underline hover:text-black dark:text-[#A3A199] dark:hover:text-white"
        >
          OpenAPI 3.1 Spec
        </a>
      </div>

      <div className="grid w-full grid-cols-1 gap-4 lg:grid-cols-3">
        {/* 1. Smart Advisor */}
        <div className="rounded-xl border border-black/8 p-3 dark:border-white/10">
          <div className="mb-2 flex items-center gap-1.5 text-xs font-medium">
            <Cpu className="h-3.5 w-3.5" />
            <span>Method &amp; Compute Auto-Advisor</span>
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <label className="flex flex-col gap-1">
              <span>Examples</span>
              <input
                type="number"
                min={1}
                value={numExamples}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setNumExamples(Number.isFinite(v) && v >= 1 ? Math.floor(v) : 1);
                }}
                className="rounded border border-black/15 bg-transparent px-2 py-1 dark:border-white/15"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span>Model Params (B)</span>
              <input
                type="number"
                min={0.1}
                step="0.1"
                value={modelParamsB}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setModelParamsB(Number.isFinite(v) && v > 0 ? v : 0.6);
                }}
                className="rounded border border-black/15 bg-transparent px-2 py-1 dark:border-white/15"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span>Local VRAM (GiB, 0=CPU)</span>
              <input
                type="number"
                min={0}
                value={localVramGib}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setLocalVramGib(Number.isFinite(v) && v >= 0 ? Math.floor(v) : 0);
                }}
                className="rounded border border-black/15 bg-transparent px-2 py-1 dark:border-white/15"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span>Deployment</span>
              <select
                value={deployment}
                onChange={(e) =>
                  setDeployment(e.target.value as "cloud_bf16" | "adapter" | "edge_q4" | "edge_q8")
                }
                className="rounded border border-black/15 bg-transparent px-2 py-1 dark:border-white/15"
              >
                <option value="edge_q4">Edge Q4 (QAT)</option>
                <option value="edge_q8">Edge Q8 (QAT)</option>
                <option value="cloud_bf16">Cloud BF16</option>
                <option value="adapter">PEFT Adapter</option>
              </select>
            </label>
          </div>
          <div className="mt-2 flex items-center justify-between text-xs">
            <label className="flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={hasTeacher}
                onChange={(e) => setHasTeacher(e.target.checked)}
              />
              <span>Teacher Distillation</span>
            </label>
            <button
              type="button"
              onClick={() => void onPlan()}
              className="rounded-lg bg-black px-3 py-1 text-xs font-medium text-white dark:bg-white dark:text-black"
            >
              Recommend Plan
            </button>
          </div>
          {planErr && (
            <div className="mt-2 flex items-center gap-1.5 text-[11px] text-red-500">
              <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
              <span>{planErr}</span>
            </div>
          )}
          {plan && (
            <div className="mt-2 rounded-lg bg-black/[0.03] p-2 text-xs dark:bg-white/[0.04]">
              <div className="flex items-center justify-between font-medium">
                <span>Method: {plan.recommendation.method}</span>
                <span className="inline-flex items-center gap-1">
                  <Cloud className="h-3 w-3" />
                  {plan.computePlan.target.kind}
                </span>
              </div>
              <p className="mt-1 text-[11px] text-[#6B6A63] dark:text-[#A3A199]">
                {plan.recommendation.rationale}
              </p>
            </div>
          )}
        </div>

        {/* 2. Production Trace Import */}
        <div className="rounded-xl border border-black/8 p-3 dark:border-white/10">
          <div className="mb-2 text-xs font-medium">Production Trace -&gt; Clean Dataset</div>
          <div className="flex flex-col gap-2 text-xs">
            <input
              type="text"
              placeholder="/path/to/prod_traces.jsonl"
              value={traceIn}
              onChange={(e) => setTraceIn(e.target.value)}
              className="rounded border border-black/15 bg-transparent px-2 py-1 dark:border-white/15"
            />
            <input
              type="text"
              placeholder="Output directory (./clean_traces)"
              value={traceOut}
              onChange={(e) => setTraceOut(e.target.value)}
              className="rounded border border-black/15 bg-transparent px-2 py-1 dark:border-white/15"
            />
            <button
              type="button"
              onClick={() => void onImportTraces()}
              disabled={!traceIn.trim()}
              className="self-end rounded-lg bg-black px-3 py-1 text-xs font-medium text-white disabled:opacity-40 dark:bg-white dark:text-black"
            >
              Import &amp; Deduplicate
            </button>
          </div>
          {traceRes && (
            <p className="mt-2 text-[11px] text-emerald-600 dark:text-emerald-400">
              Imported {traceRes.trainExamples} train / {traceRes.evalExamples} eval (dedup{" "}
              {traceRes.deduplicated}, secrets blocked {traceRes.rejectedSecrets}).
            </p>
          )}
          {traceErr && (
            <div className="mt-2 flex items-center gap-1.5 text-[11px] text-red-500">
              <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
              <span>{traceErr}</span>
            </div>
          )}
        </div>

        {/* 3. tensa.artifact/1 Probe Verifier */}
        <div className="rounded-xl border border-black/8 p-3 dark:border-white/10">
          <div className="mb-2 flex items-center gap-1.5 text-xs font-medium">
            <FileCheck2 className="h-3.5 w-3.5" />
            <span>tensa.artifact/1 Cryptographic &amp; Probe Verify</span>
          </div>
          <div className="flex flex-col gap-2 text-xs">
            <input
              type="text"
              placeholder="/path/to/exported_artifact"
              value={artifactDir}
              onChange={(e) => setArtifactDir(e.target.value)}
              className="rounded border border-black/15 bg-transparent px-2 py-1 dark:border-white/15"
            />
            <input
              type="text"
              placeholder="Optional serving model dir (probe check)"
              value={modelDir}
              onChange={(e) => setModelDir(e.target.value)}
              className="rounded border border-black/15 bg-transparent px-2 py-1 dark:border-white/15"
            />
            <button
              type="button"
              onClick={() => void onVerifyArtifact()}
              disabled={!artifactDir.trim()}
              className="self-end rounded-lg bg-black px-3 py-1 text-xs font-medium text-white disabled:opacity-40 dark:bg-white dark:text-black"
            >
              Verify Artifact
            </button>
          </div>
          {verifyRes && (
            <div className="mt-2 flex items-center gap-1.5 text-[11px] text-emerald-600 dark:text-emerald-400">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
              <span>
                Verified {verifyRes.filesChecked} files ({verifyRes.schema ?? "legacy"}, probe=
                {String(verifyRes.probeVerified)})
              </span>
            </div>
          )}
          {verifyErr && (
            <div className="mt-2 flex items-center gap-1.5 text-[11px] text-red-500">
              <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
              <span>{verifyErr}</span>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
