import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2, RefreshCw, ShieldAlert, ShieldCheck } from "lucide-react";
import { verifyTrainArtifact, type ArtifactVerifyResponse } from "../../trainApi";

export function ArtifactVerificationBadge({
  artifactDir,
  modelDir,
  autoRun = true,
}: {
  artifactDir: string;
  modelDir?: string;
  autoRun?: boolean;
}) {
  const [strict, setStrict] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ArtifactVerifyResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const reqIdRef = useRef(0);

  const runVerify = useCallback(async () => {
    if (!artifactDir.trim()) return;
    const reqId = ++reqIdRef.current;
    setBusy(true);
    setError(null);
    try {
      const res = await verifyTrainArtifact({
        artifactDir: artifactDir.trim(),
        ...(modelDir?.trim() ? { modelDir: modelDir.trim() } : {}),
        strict,
      });
      if (reqId !== reqIdRef.current) return;
      setResult(res);
    } catch (e) {
      if (reqId !== reqIdRef.current) return;
      setResult(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === reqIdRef.current) {
        setBusy(false);
      }
    }
  }, [artifactDir, modelDir, strict]);

  useEffect(() => {
    if (!autoRun || !artifactDir.trim()) return;
    void runVerify();
    return () => {
      reqIdRef.current += 1;
    };
  }, [autoRun, artifactDir, runVerify]);

  return (
    <div
      className={`rounded-xl border p-3 text-xs ${
        error
          ? "border-red-500/35 bg-red-500/[0.06]"
          : result?.verified
            ? "border-emerald-500/35 bg-emerald-500/[0.06]"
            : "border-black/10 bg-[#FAF9F5] dark:border-white/10 dark:bg-[#141413]"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          {busy ? (
            <Loader2 className="h-4 w-4 animate-spin text-[#D97757]" />
          ) : error ? (
            <ShieldAlert className="h-4 w-4 text-red-600 dark:text-red-400" />
          ) : (
            <ShieldCheck className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
          )}
          <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
            {busy
              ? "Verifying tensa.artifact/1 Integrity & Chat Template Probe..."
              : error
                ? "Artifact Verification Failed"
                : result?.verified
                  ? `${result.schema ?? "tensa.artifact/1"} Cryptographically Verified`
                  : "Artifact Not Verified Yet"}
          </span>
          {result?.verified && (
            <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
              <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-emerald-700 dark:text-emerald-300">
                SHA-256 · {result.filesChecked} files
              </span>
              {result.kind && (
                <span className="rounded-full bg-black/5 px-2 py-0.5 text-[#4A4945] dark:bg-white/10 dark:text-[#C5C3BB]">
                  {result.kind}
                </span>
              )}
              {result.probeVerified && (
                <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-emerald-700 dark:text-emerald-300">
                  Template Probe Matched
                </span>
              )}
              {result.tokenizerVerified && (
                <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-emerald-700 dark:text-emerald-300">
                  Tokenizer SHA Matched
                </span>
              )}
              {result.legacyCompat && (
                <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-amber-700 dark:text-amber-300">
                  Legacy Compat (No Manifest)
                </span>
              )}
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          <label className="inline-flex items-center gap-1 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
            <input
              type="checkbox"
              checked={strict}
              onChange={(e) => setStrict(e.target.checked)}
              className="accent-[#D97757]"
            />
            Strict
          </label>
          <button
            type="button"
            disabled={busy}
            onClick={() => void runVerify()}
            className="inline-flex items-center gap-1 rounded-lg border border-black/10 bg-white px-2.5 py-1 text-[11px] font-medium text-[#141413] hover:bg-black/5 disabled:opacity-50 dark:border-white/12 dark:bg-[#1A1917] dark:text-[#F4F3EE]"
          >
            <RefreshCw className={`h-3 w-3 ${busy ? "animate-spin" : ""}`} />
            Re-Verify
          </button>
        </div>
      </div>

      {error && (
        <p className="mt-1.5 font-mono text-[11px] text-red-700 dark:text-red-300">{error}</p>
      )}
      {result?.warnings && result.warnings.length > 0 && (
        <div className="mt-1.5 space-y-0.5 text-[11px] text-amber-700 dark:text-amber-300">
          {result.warnings.map((w, i) => (
            <div key={i}>• {w}</div>
          ))}
        </div>
      )}
    </div>
  );
}
