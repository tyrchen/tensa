import { useCallback, useEffect, useState } from "react";
import {
  Cpu,
  GitBranch,
  Layers,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Send,
  Trash2,
} from "lucide-react";
import { formatBytes } from "../../runtimeApi";
import {
  deleteCartridge,
  deleteWorkbenchRouter,
  evaluateRoutePrompt,
  fetchCartridges,
  fetchLmModels,
  fetchWorkbenchRouters,
  launchCartridgeTrainJob,
  launchRouterTrainJob,
  registerCartridge,
  upsertWorkbenchRouter,
  type CartridgeInfo,
  type LmModelsResponse,
  type RouteEvalResponse,
  type RouterCandidateSpec,
  type WorkbenchCartridgeRecord,
  type WorkbenchRouterRecord,
} from "../../trainApi";

export function CartridgeRouterWorkbench({
  onNotice,
  onError,
  onOpenWorkers,
}: {
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
  onOpenWorkers?: () => void;
}) {
  const [loading, setLoading] = useState(false);
  const [lmStatus, setLmStatus] = useState<LmModelsResponse | null>(null);
  const [cartridges, setCartridges] = useState<CartridgeInfo[]>([]);
  const [cartRecords, setCartRecords] = useState<WorkbenchCartridgeRecord[]>([]);
  const [routers, setRouters] = useState<WorkbenchRouterRecord[]>([]);

  // Register Cartridge form
  const [cartName, setCartName] = useState("");
  const [cartPath, setCartPath] = useState("./cartridges/docs");
  const [cartDesc, setCartDesc] = useState("");
  const [cartBusy, setCartBusy] = useState(false);

  // Train Cartridge Job form
  const [trainCartModel, setTrainCartModel] = useState("qwen3-1.7b");
  const [trainCartData, setTrainCartData] = useState("./docs");
  const [trainCartOut, setTrainCartOut] = useState("./cartridges/new_cartridge");
  const [trainCartTokens, setTrainCartTokens] = useState(64);
  const [trainCartBusy, setTrainCartBusy] = useState(false);

  // Upsert Model Router form
  const [routerName, setRouterName] = useState("default-router");
  const [truncateLayers, setTruncateLayers] = useState(4);
  const [temperature, setTemperature] = useState(1.0);
  const [candidates, setCandidates] = useState<RouterCandidateSpec[]>([
    {
      modelId: "qwen3-0.6b",
      cost: 0.1,
      qualityPrior: 0.0,
      keywords: ["summarize", "classify", "quick"],
    },
    {
      modelId: "qwen3-1.7b",
      cost: 0.35,
      qualityPrior: 0.25,
      keywords: ["json", "extract", "chat"],
    },
    {
      modelId: "qwen4-32b",
      cost: 0.9,
      qualityPrior: 0.55,
      keywords: ["rust", "algorithm", "proof", "code"],
    },
  ]);
  const [newCandModel, setNewCandModel] = useState("");
  const [newCandCost, setNewCandCost] = useState("0.5");
  const [newCandKeywords, setNewCandKeywords] = useState("");
  const [routerBusy, setRouterBusy] = useState(false);

  // Live Prompt Route Tester
  const [selectedRouter, setSelectedRouter] = useState<string>("");
  const [testPrompt, setTestPrompt] = useState(
    "Write a lock-free Rust ring buffer algorithm with memory ordering proof.",
  );
  const [lambdaVal, setLambdaVal] = useState<number>(0.25);
  const [routeBusy, setRouteBusy] = useState(false);
  const [routeResult, setRouteResult] = useState<RouteEvalResponse | null>(null);

  // Train Router Job form
  const [trainRouterModel, setTrainRouterModel] = useState("qwen3-1.7b");
  const [trainRouterData, setTrainRouterData] = useState("./routing_labels.jsonl");
  const [trainRouterOut, setTrainRouterOut] = useState("./routers/trained_router");
  const [trainRouterBusy, setTrainRouterBusy] = useState(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const [lm, cs, rs] = await Promise.all([
        fetchLmModels().catch(() => null),
        fetchCartridges().catch(() => ({ cartridges: [], records: [] })),
        fetchWorkbenchRouters().catch(() => ({ routers: [] })),
      ]);
      setLmStatus(lm);
      setCartridges(cs.cartridges);
      setCartRecords(cs.records ?? []);
      setRouters(rs.routers);
      setSelectedRouter((prev) => {
        if (prev && rs.routers.some((r) => r.name === prev)) return prev;
        return rs.routers[0]?.name ?? lm?.routers[0]?.name ?? "";
      });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const handleRegisterCartridge = async () => {
    if (!cartName.trim() || !cartPath.trim()) {
      onError("Cartridge name and directory path are required.");
      return;
    }
    setCartBusy(true);
    onError(null);
    onNotice(null);
    try {
      await registerCartridge({
        name: cartName.trim(),
        path: cartPath.trim(),
        description: cartDesc.trim() || undefined,
      });
      onNotice(`Registered Context Cartridge \`${cartName.trim()}\`.`);
      setCartName("");
      setCartDesc("");
      await refresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setCartBusy(false);
    }
  };

  const handleDeleteCartridge = async (name: string) => {
    onError(null);
    try {
      await deleteCartridge(name);
      onNotice(`Deleted Context Cartridge \`${name}\`.`);
      await refresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleLaunchCartridgeTrain = async () => {
    setTrainCartBusy(true);
    onError(null);
    onNotice(null);
    try {
      const task = await launchCartridgeTrainJob({
        model: trainCartModel.trim(),
        dataPath: trainCartData.trim(),
        outDir: trainCartOut.trim(),
        numPrefixTokens: trainCartTokens,
        epochs: 3,
      });
      onNotice(`Queued Context Cartridge training task ${task.taskId}.`);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setTrainCartBusy(false);
    }
  };

  const handleAddCandidate = () => {
    const id = newCandModel.trim();
    if (!id) return;
    const cost = Math.max(0, Number(newCandCost) || 0.25);
    const keywords = newCandKeywords
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    setCandidates((prev) => [...prev, { modelId: id, cost, qualityPrior: 0, keywords }]);
    setNewCandModel("");
    setNewCandKeywords("");
  };

  const handleSaveRouter = async () => {
    if (!routerName.trim() || candidates.length === 0) {
      onError("Router name and at least one candidate model are required.");
      return;
    }
    setRouterBusy(true);
    onError(null);
    onNotice(null);
    try {
      await upsertWorkbenchRouter({
        name: routerName.trim(),
        truncateLayers,
        temperature,
        candidates,
      });
      onNotice(`Saved Model Router \`${routerName.trim()}\` with ${candidates.length} candidates.`);
      setSelectedRouter(routerName.trim());
      await refresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setRouterBusy(false);
    }
  };

  const handleDeleteRouter = async (name: string) => {
    onError(null);
    try {
      await deleteWorkbenchRouter(name);
      onNotice(`Removed Model Router \`${name}\`.`);
      await refresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleTestRoute = async () => {
    if (!testPrompt.trim()) {
      onError("Enter a prompt to test routing.");
      return;
    }
    setRouteBusy(true);
    onError(null);
    try {
      const res = await evaluateRoutePrompt({
        prompt: testPrompt.trim(),
        router: selectedRouter || undefined,
        lambda: lambdaVal,
      });
      setRouteResult(res);
    } catch (e) {
      setRouteResult(null);
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setRouteBusy(false);
    }
  };

  const handleLaunchRouterTrain = async () => {
    if (candidates.length < 2) {
      onError("At least 2 candidate models are required to train a Model Router.");
      return;
    }
    setTrainRouterBusy(true);
    onError(null);
    onNotice(null);
    try {
      const task = await launchRouterTrainJob({
        model: trainRouterModel.trim(),
        dataPath: trainRouterData.trim(),
        outDir: trainRouterOut.trim(),
        truncateLayers,
        candidates: candidates.map((c) => c.modelId),
        epochs: 5,
      });
      onNotice(`Queued Model Router training task ${task.taskId}.`);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setTrainRouterBusy(false);
    }
  };

  return (
    <div className="w-full min-w-0 space-y-4">
      {/* Status Banner */}
      <div className="flex w-full flex-wrap items-center justify-between gap-3 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
            <GitBranch className="h-4 w-4 text-[#D97757]" />
            Context Cartridges &amp; Truncated-Depth Model Router Workbench
          </h2>
          <p className="mt-0.5 text-xs text-[#6B6A64] dark:text-[#9E9C94]">
            Compress long corpora into hot-swappable soft-prefix Context Cartridges, configure
            cost-aware candidate pools, and test live prompt routing (`POST /v1/route`).
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <span className="rounded-lg bg-black/5 px-2.5 py-1 text-[#141413] dark:bg-white/10 dark:text-[#F4F3EE]">
            backbone: {lmStatus?.modelId ?? "workbench-standalone"}
          </span>
          <span className="rounded-lg bg-[#D97757]/12 px-2.5 py-1 text-[#D97757]">
            {cartridges.length} cartridges · {routers.length || lmStatus?.routers.length || 0}{" "}
            routers
          </span>
          {onOpenWorkers && (
            <button
              type="button"
              onClick={onOpenWorkers}
              className="rounded-lg border border-black/10 px-2.5 py-1 font-sans text-xs font-medium hover:bg-black/5 dark:border-white/12"
            >
              Worker Queue
            </button>
          )}
          <button
            type="button"
            onClick={() => void refresh()}
            disabled={loading}
            className="inline-flex items-center gap-1 rounded-lg border border-black/10 px-2.5 py-1 font-sans text-xs font-medium hover:bg-black/5 disabled:opacity-50 dark:border-white/12"
          >
            <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* Main 2-Column Full-Width Workbench */}
      <div className="grid w-full grid-cols-1 gap-4 xl:grid-cols-2">
        {/* LEFT: Context Cartridges */}
        <div className="min-w-0 space-y-4 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <Layers className="h-4 w-4 text-[#D97757]" />
              Context Cartridges (`/v1/lm/cartridges`)
            </h3>
            <span className="font-mono text-[11px] text-[#7D7B74]">
              {cartridges.length} active
            </span>
          </div>

          {/* Registered List */}
          {cartridges.length === 0 ? (
            <div className="rounded-xl border border-dashed border-black/10 p-5 text-center text-xs text-[#7D7B74] dark:border-white/10">
              No Context Cartridges registered yet. Register an existing cartridge directory below
              or queue a cartridge compression job.
            </div>
          ) : (
            <div className="space-y-2">
              {cartridges.map((c) => {
                const rec = cartRecords.find((r) => r.name === c.name);
                const slots = c.num_slots ?? c.numSlots ?? rec?.numPrefixTokens ?? 64;
                const hidden = c.hidden_size ?? c.hiddenSize ?? rec?.hiddenSize ?? 2048;
                const mem = c.memory_bytes ?? c.memoryBytes ?? slots * hidden * 2;
                return (
                  <div
                    key={c.name}
                    className="flex items-center justify-between gap-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]"
                  >
                    <div className="min-w-0">
                      <div className="font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                        cartridge:{c.name}
                      </div>
                      <div className="mt-0.5 font-mono text-[10px] text-[#7D7B74]">
                        {slots} prefix slots · hidden {hidden} · {formatBytes(mem)}
                        {rec?.path ? ` · ${rec.path}` : ""}
                      </div>
                      {rec?.description && (
                        <div className="mt-0.5 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                          {rec.description}
                        </div>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => void handleDeleteCartridge(c.name)}
                      className="rounded-lg p-1.5 text-red-600 hover:bg-red-500/10 dark:text-red-400"
                      title="Remove cartridge"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                );
              })}
            </div>
          )}

          {/* Register Cartridge Form */}
          <div className="space-y-2.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Register Existing Context Cartridge
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <input
                value={cartName}
                onChange={(e) => setCartName(e.target.value)}
                placeholder="Cartridge name (e.g. api-docs)"
                className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
              <input
                value={cartPath}
                onChange={(e) => setCartPath(e.target.value)}
                placeholder="Directory path on disk"
                className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
            </div>
            <div className="flex gap-2">
              <input
                value={cartDesc}
                onChange={(e) => setCartDesc(e.target.value)}
                placeholder="Optional corpus note..."
                className="min-w-0 flex-1 rounded-lg border border-black/10 bg-white px-2.5 py-1.5 text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
              <button
                type="button"
                disabled={cartBusy}
                onClick={() => void handleRegisterCartridge()}
                className="inline-flex items-center gap-1 rounded-lg bg-[#141413] px-3 py-1.5 font-semibold text-white hover:opacity-90 disabled:opacity-50 dark:bg-[#F4F3EE] dark:text-[#141413]"
              >
                {cartBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
                Register
              </button>
            </div>
          </div>

          {/* Launch Cartridge Training Job */}
          <div className="space-y-2.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Train New Context Cartridge (Soft-Prefix Distillation)
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <label className="space-y-1">
                <span className="text-[11px] text-[#7D7B74]">Base Model</span>
                <input
                  value={trainCartModel}
                  onChange={(e) => setTrainCartModel(e.target.value)}
                  className="w-full rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[#7D7B74]">Prefix Tokens</span>
                <input
                  type="number"
                  min={4}
                  max={1024}
                  value={trainCartTokens}
                  onChange={(e) => setTrainCartTokens(Number(e.target.value) || 64)}
                  className="w-full rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[#7D7B74]">Corpus Path</span>
                <input
                  value={trainCartData}
                  onChange={(e) => setTrainCartData(e.target.value)}
                  className="w-full rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[#7D7B74]">Output Directory</span>
                <input
                  value={trainCartOut}
                  onChange={(e) => setTrainCartOut(e.target.value)}
                  className="w-full rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
            </div>
            <button
              type="button"
              disabled={trainCartBusy}
              onClick={() => void handleLaunchCartridgeTrain()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#D97757] px-3 py-1.5 font-semibold text-white hover:opacity-90 disabled:opacity-50"
            >
              {trainCartBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Queue Cartridge Training
            </button>
          </div>
        </div>

        {/* RIGHT: Model Router & Live Routing Tester */}
        <div className="min-w-0 space-y-4 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <Cpu className="h-4 w-4 text-[#D97757]" />
              Model Router &amp; Live Prompt Routing (`POST /v1/route`)
            </h3>
            <span className="font-mono text-[11px] text-[#7D7B74]">
              {routers.length} configured
            </span>
          </div>

          {/* Existing Routers */}
          {routers.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {routers.map((r) => (
                <div
                  key={r.name}
                  className={`inline-flex items-center gap-2 rounded-xl border px-3 py-1.5 text-xs ${
                    selectedRouter === r.name
                      ? "border-[#D97757] bg-[#D97757]/10 text-[#141413] dark:text-[#F4F3EE]"
                      : "border-black/8 bg-[#FAF9F5] text-[#6B6A64] dark:border-white/10 dark:bg-[#141413]"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedRouter(r.name);
                      setRouterName(r.name);
                      setTruncateLayers(r.truncateLayers);
                      setTemperature(r.temperature);
                      setCandidates(r.candidates);
                    }}
                    className="font-mono font-semibold"
                  >
                    {r.name} ({r.candidates.length})
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleDeleteRouter(r.name)}
                    className="text-red-500 hover:text-red-700"
                    title="Delete router"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              ))}
            </div>
          )}

          {/* Live Route Evaluator */}
          <div className="space-y-2.5 rounded-xl border border-[#D97757]/25 bg-[#FFF8F5] p-3 text-xs dark:bg-[#231B17]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Live Prompt Routing Test
              </span>
              <div className="flex items-center gap-2 font-mono text-[11px]">
                <label className="flex items-center gap-1.5">
                  <span>λ cost weight: {lambdaVal.toFixed(2)}</span>
                  <input
                    type="range"
                    min={0}
                    max={2}
                    step={0.05}
                    value={lambdaVal}
                    onChange={(e) => setLambdaVal(Number(e.target.value))}
                    className="w-24 accent-[#D97757]"
                  />
                </label>
              </div>
            </div>
            <textarea
              rows={2}
              value={testPrompt}
              onChange={(e) => setTestPrompt(e.target.value)}
              placeholder="Enter a user prompt to route across candidate models..."
              className="w-full rounded-lg border border-black/10 bg-white p-2 text-xs dark:border-white/12 dark:bg-[#1A1917]"
            />
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-[10px] text-[#7D7B74]">
                U_i = P(best_i | prompt) − λ · cost_i
              </span>
              <button
                type="button"
                disabled={routeBusy}
                onClick={() => void handleTestRoute()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#D97757] px-3 py-1.5 font-semibold text-white hover:opacity-90 disabled:opacity-50"
              >
                {routeBusy ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Send className="h-3.5 w-3.5" />
                )}
                Route Prompt
              </button>
            </div>

            {routeResult && (
              <div className="space-y-2 rounded-lg border border-black/8 bg-white p-2.5 dark:border-white/10 dark:bg-[#1A1917]">
                <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                  <span>
                    Selected:{" "}
                    <strong className="text-[#D97757]">{routeResult.selectedModel}</strong>
                  </span>
                  <span className="text-[#7D7B74]">
                    router `{routeResult.router}` · {routeResult.latencyMs.toFixed(2)} ms
                  </span>
                </div>
                <div className="space-y-1.5">
                  {routeResult.probabilities.map((p, idx) => {
                    const label =
                      routeResult.candidates?.[idx] ??
                      candidates[idx]?.modelId ??
                      `candidate-${idx + 1}`;
                    const util = routeResult.utilities[idx] ?? 0;
                    const chosen = label === routeResult.selectedModel;
                    return (
                      <div key={`${label}-${idx}`} className="space-y-0.5">
                        <div className="flex justify-between font-mono text-[10px]">
                          <span className={chosen ? "font-semibold text-[#D97757]" : ""}>
                            {label}
                          </span>
                          <span>
                            p={(p * 100).toFixed(1)}% · U={util.toFixed(3)}
                          </span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-black/8 dark:bg-white/10">
                          <div
                            className={`h-full rounded-full ${
                              chosen ? "bg-[#D97757]" : "bg-[#7D7B74]/60"
                            }`}
                            style={{ width: `${Math.max(2, Math.min(100, p * 100))}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* Candidate Model Builder */}
          <div className="space-y-2.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Configure Router &amp; Candidate Models
              </span>
              <button
                type="button"
                disabled={routerBusy}
                onClick={() => void handleSaveRouter()}
                className="inline-flex items-center gap-1 rounded-lg bg-[#141413] px-3 py-1 font-semibold text-white hover:opacity-90 disabled:opacity-50 dark:bg-[#F4F3EE] dark:text-[#141413]"
              >
                {routerBusy ? <Loader2 className="h-3 w-3 animate-spin" /> : null}
                Save Router
              </button>
            </div>
            <div className="grid grid-cols-3 gap-2">
              <label className="space-y-1">
                <span className="text-[10px] text-[#7D7B74]">Router Name</span>
                <input
                  value={routerName}
                  onChange={(e) => setRouterName(e.target.value)}
                  className="w-full rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-[#7D7B74]">Truncate Layers</span>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={truncateLayers}
                  onChange={(e) => setTruncateLayers(Number(e.target.value) || 4)}
                  className="w-full rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-[#7D7B74]">Calibration Temp</span>
                <input
                  type="number"
                  step={0.1}
                  min={0.1}
                  max={10}
                  value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value) || 1.0)}
                  className="w-full rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
            </div>

            <div className="space-y-1">
              {candidates.map((c, idx) => (
                <div
                  key={`${c.modelId}-${idx}`}
                  className="flex items-center justify-between gap-2 rounded-lg border border-black/6 bg-white px-2.5 py-1.5 font-mono text-[11px] dark:border-white/10 dark:bg-[#1A1917]"
                >
                  <span className="truncate font-semibold">{c.modelId}</span>
                  <div className="flex items-center gap-2 text-[10px] text-[#7D7B74]">
                    <span>cost={c.cost}</span>
                    {c.keywords.length > 0 && <span>[{c.keywords.join(", ")}]</span>}
                    <button
                      type="button"
                      onClick={() =>
                        setCandidates((prev) => prev.filter((_, i) => i !== idx))
                      }
                      className="text-red-500 hover:text-red-700"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              ))}
            </div>

            <div className="flex flex-wrap gap-1.5">
              <input
                value={newCandModel}
                onChange={(e) => setNewCandModel(e.target.value)}
                placeholder="Candidate modelId"
                className="min-w-[120px] flex-1 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
              <input
                value={newCandCost}
                onChange={(e) => setNewCandCost(e.target.value)}
                placeholder="cost"
                className="w-16 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
              <input
                value={newCandKeywords}
                onChange={(e) => setNewCandKeywords(e.target.value)}
                placeholder="keywords (comma-sep)"
                className="min-w-[120px] flex-1 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
              <button
                type="button"
                onClick={handleAddCandidate}
                className="rounded-lg border border-black/10 bg-white px-2.5 py-1 text-xs font-medium hover:bg-black/5 dark:border-white/12 dark:bg-[#1A1917]"
              >
                + Add
              </button>
            </div>
          </div>

          {/* Launch Router Training Job */}
          <div className="space-y-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Train Truncated-Depth Model Router
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              <input
                value={trainRouterModel}
                onChange={(e) => setTrainRouterModel(e.target.value)}
                placeholder="Base model"
                className="rounded-lg border border-black/10 bg-white px-2 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
              <input
                value={trainRouterData}
                onChange={(e) => setTrainRouterData(e.target.value)}
                placeholder="Oracle routing JSONL"
                className="rounded-lg border border-black/10 bg-white px-2 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
              <input
                value={trainRouterOut}
                onChange={(e) => setTrainRouterOut(e.target.value)}
                placeholder="Output dir"
                className="rounded-lg border border-black/10 bg-white px-2 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
            </div>
            <button
              type="button"
              disabled={trainRouterBusy}
              onClick={() => void handleLaunchRouterTrain()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#D97757] px-3 py-1.5 font-semibold text-white hover:opacity-90 disabled:opacity-50"
            >
              {trainRouterBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Queue Router Training ({candidates.length} candidates)
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
