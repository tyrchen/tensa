import {
  Bot,
  Camera,
  FolderDown,
  FolderUp,
  Loader2,
  RotateCcw,
  Trash2,
} from "lucide-react";
import { useState } from "react";
import {
  createSessionSnapshot,
  deleteSessionSnapshot,
  loadSessionState,
  restoreSessionSnapshot,
  runSessionAgentRollout,
  saveSessionState,
  type AgentRolloutResponse,
  type TrainSessionInfo,
} from "../../trainApi";

interface SessionPrimitivesPanelProps {
  session: TrainSessionInfo | null;
  onSessionUpdated: (updated?: TrainSessionInfo) => void;
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
}

export function SessionPrimitivesPanel({
  session,
  onSessionUpdated,
  onNotice,
  onError,
}: SessionPrimitivesPanelProps) {
  const [snapName, setSnapName] = useState("baseline");
  const [snapBusy, setSnapBusy] = useState(false);

  const [stateDir, setStateDir] = useState("./session_ckpt");
  const [stateBusy, setStateBusy] = useState(false);
  const [lastBlake3, setLastBlake3] = useState<string | null>(null);

  const [agentPrompt, setAgentPrompt] = useState("Compute 19 * 23 and explain briefly.");
  const [agentTurnsRaw, setAgentTurnsRaw] = useState(
    '<tool_call>{"name":"calculator","arguments":{"expr":"19 * 23"}}</tool_call>\nThe answer is 437.',
  );
  const [agentVerifier, setAgentVerifier] = useState("contains");
  const [agentExpected, setAgentExpected] = useState("437");
  const [agentPeersRaw, setAgentPeersRaw] = useState("0.0, 1.0, 0.0");
  const [agentAdvKind, setAgentAdvKind] = useState<"grpo" | "rloo" | "dr_grpo">("grpo");
  const [agentBusy, setAgentBusy] = useState(false);
  const [agentResult, setAgentResult] = useState<AgentRolloutResponse | null>(null);

  const sid = session?.sessionId ?? null;

  const handleCreateSnap = async () => {
    if (!sid || !snapName.trim()) return;
    setSnapBusy(true);
    onError(null);
    try {
      const res = await createSessionSnapshot(sid, snapName.trim());
      onNotice(
        `Captured in-memory snapshot "${res.name}" at step ${res.step} (${res.snapshotCount} total).`,
      );
      onSessionUpdated();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setSnapBusy(false);
    }
  };

  const handleRestoreSnap = async (name: string) => {
    if (!sid) return;
    setSnapBusy(true);
    onError(null);
    try {
      const info = await restoreSessionSnapshot(sid, name);
      onNotice(`Restored LoRA weights from snapshot "${name}" (step ${info.step}).`);
      onSessionUpdated(info);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setSnapBusy(false);
    }
  };

  const handleDeleteSnap = async (name: string) => {
    if (!sid) return;
    setSnapBusy(true);
    onError(null);
    try {
      const info = await deleteSessionSnapshot(sid, name);
      onNotice(`Deleted snapshot "${name}".`);
      onSessionUpdated(info);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setSnapBusy(false);
    }
  };

  const handleSaveState = async () => {
    if (!sid || !stateDir.trim()) return;
    setStateBusy(true);
    onError(null);
    try {
      const res = await saveSessionState(sid, stateDir.trim());
      setLastBlake3(res.stateBlake3);
      onNotice(`Saved full optimizer + LoRA state at step ${res.step} to ${res.outDir}.`);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setStateBusy(false);
    }
  };

  const handleLoadState = async () => {
    if (!sid || !stateDir.trim()) return;
    setStateBusy(true);
    onError(null);
    try {
      const info = await loadSessionState(sid, stateDir.trim());
      onNotice(`Loaded checkpoint state (resumed at step ${info.step}).`);
      onSessionUpdated(info);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setStateBusy(false);
    }
  };

  const handleRunAgentRollout = async () => {
    if (!sid || !agentPrompt.trim()) return;
    const turns = agentTurnsRaw
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean);
    if (turns.length === 0) {
      onError("Provide at least one assistant turn for agent rollout.");
      return;
    }
    const peerRewards = agentPeersRaw
      .split(",")
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n));
    setAgentBusy(true);
    onError(null);
    try {
      const res = await runSessionAgentRollout(sid, {
        prompt: agentPrompt.trim(),
        turns,
        verifier: agentVerifier.trim() || undefined,
        expected: agentExpected.trim(),
        peerRewards,
        advantageKind: agentAdvKind,
      });
      setAgentResult(res);
      onNotice(
        `Agent rollout executed ${res.episode.toolCallsExecuted} tool calls · reward=${res.reward.toFixed(2)}`,
      );
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setAgentBusy(false);
    }
  };

  return (
    <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-12">
      {/* Left 5 cols: Snapshots & Full-State Checkpoints */}
      <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-5 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
            <Camera className="h-4 w-4 text-[#D97757]" />
            Snapshots &amp; Full-State Checkpoints
          </h2>
          <span className="font-mono text-[10px] text-[#7D7B74]">/snapshot · /save_state</span>
        </div>

        {/* In-Memory Snapshots */}
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            <input
              value={snapName}
              onChange={(e) => setSnapName(e.target.value)}
              placeholder="snapshot-name"
              className="min-w-0 flex-1 rounded-xl border border-black/12 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
            />
            <button
              type="button"
              disabled={!sid || snapBusy || !snapName.trim()}
              onClick={() => void handleCreateSnap()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[#c56343] disabled:opacity-45"
            >
              {snapBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Camera className="h-3.5 w-3.5" />}
              Snapshot
            </button>
          </div>

          <div className="space-y-1.5">
            {!session || session.snapshots.length === 0 ? (
              <p className="text-[11px] text-[#7D7B74]">
                No in-memory snapshots yet. Capture a snapshot before risky RL steps to restore
                weights in &lt;1 ms.
              </p>
            ) : (
              session.snapshots.map((name) => (
                <div
                  key={name}
                  className="flex items-center justify-between gap-2 rounded-xl border border-black/8 bg-[#FAF9F5] px-3 py-1.5 text-xs dark:border-white/10 dark:bg-[#141413]"
                >
                  <span className="truncate font-mono font-medium text-[#141413] dark:text-[#F4F3EE]">
                    {name}
                  </span>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={snapBusy}
                      onClick={() => void handleRestoreSnap(name)}
                      className="inline-flex items-center gap-1 rounded-lg border border-black/10 bg-white px-2 py-1 text-[11px] font-medium hover:border-[#D97757] hover:text-[#D97757] dark:border-white/12 dark:bg-[#1A1917]"
                    >
                      <RotateCcw className="h-3 w-3" />
                      Restore
                    </button>
                    <button
                      type="button"
                      disabled={snapBusy}
                      onClick={() => void handleDeleteSnap(name)}
                      title={`Delete snapshot ${name}`}
                      className="rounded-lg p-1 text-[#7D7B74] hover:bg-red-500/15 hover:text-red-600"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Disk Full-State Checkpoint */}
        <div className="space-y-2 border-t border-black/8 pt-3 dark:border-white/10">
          <div className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
            Atomic Disk Checkpoint (LoRA + AdamW Moments + Step)
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              value={stateDir}
              onChange={(e) => setStateDir(e.target.value)}
              placeholder="./session_ckpt"
              className="min-w-0 flex-1 rounded-xl border border-black/12 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
            />
            <button
              type="button"
              disabled={!sid || stateBusy || !stateDir.trim()}
              onClick={() => void handleSaveState()}
              className="inline-flex items-center gap-1 rounded-xl border border-black/12 bg-[#FAF9F5] px-2.5 py-1.5 text-xs font-medium hover:border-[#D97757] disabled:opacity-45 dark:border-white/12 dark:bg-[#141413]"
            >
              <FolderDown className="h-3.5 w-3.5" />
              Save State
            </button>
            <button
              type="button"
              disabled={!sid || stateBusy || !stateDir.trim()}
              onClick={() => void handleLoadState()}
              className="inline-flex items-center gap-1 rounded-xl border border-black/12 bg-[#FAF9F5] px-2.5 py-1.5 text-xs font-medium hover:border-[#D97757] disabled:opacity-45 dark:border-white/12 dark:bg-[#141413]"
            >
              <FolderUp className="h-3.5 w-3.5" />
              Load State
            </button>
          </div>
          {lastBlake3 && (
            <div className="truncate font-mono text-[10px] text-emerald-700 dark:text-emerald-300">
              BLAKE3: {lastBlake3}
            </div>
          )}
        </div>
      </div>

      {/* Right 7 cols: Multi-Turn Agent Rollout Debugger */}
      <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-7 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
            <Bot className="h-4 w-4 text-[#D97757]" />
            Multi-Turn Tool-Call Agent Rollout &amp; Advantage Debugger
          </h2>
          <span className="font-mono text-[10px] text-[#7D7B74]">POST /agent_rollout</span>
        </div>

        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          <label className="sm:col-span-2">
            <span className="mb-1 block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
              Agent Task Prompt
            </span>
            <input
              value={agentPrompt}
              onChange={(e) => setAgentPrompt(e.target.value)}
              className="w-full rounded-xl border border-black/12 bg-[#FAF9F5] px-3 py-1.5 text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
            />
          </label>
          <label className="sm:col-span-2">
            <span className="mb-1 block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
              Assistant Turns (1 turn per line; supports &lt;tool_call&gt; JSON blocks)
            </span>
            <textarea
              rows={2}
              value={agentTurnsRaw}
              onChange={(e) => setAgentTurnsRaw(e.target.value)}
              className="w-full rounded-xl border border-black/12 bg-[#FAF9F5] p-2 font-mono text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
            />
          </label>
          <div className="flex gap-2">
            <input
              value={agentVerifier}
              onChange={(e) => setAgentVerifier(e.target.value)}
              placeholder="verifier (exact/contains/json)"
              className="w-1/2 rounded-xl border border-black/12 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
            <input
              value={agentExpected}
              onChange={(e) => setAgentExpected(e.target.value)}
              placeholder="expected"
              className="w-1/2 rounded-xl border border-black/12 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
          </div>
          <div className="flex items-center gap-2">
            <input
              value={agentPeersRaw}
              onChange={(e) => setAgentPeersRaw(e.target.value)}
              placeholder="peer rewards e.g. 0,1,0"
              className="min-w-0 flex-1 rounded-xl border border-black/12 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
            <select
              value={agentAdvKind}
              onChange={(e) =>
                setAgentAdvKind(e.target.value as "grpo" | "rloo" | "dr_grpo")
              }
              className="rounded-xl border border-black/12 bg-[#FAF9F5] px-2 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            >
              <option value="grpo">GRPO</option>
              <option value="rloo">RLOO</option>
              <option value="dr_grpo">Dr.GRPO</option>
            </select>
            <button
              type="button"
              disabled={!sid || agentBusy}
              onClick={() => void handleRunAgentRollout()}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-[#141413] px-3 py-1.5 text-xs font-semibold text-white transition hover:opacity-90 disabled:opacity-45 dark:bg-[#F4F3EE] dark:text-[#141413]"
            >
              {agentBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Bot className="h-3.5 w-3.5" />}
              Execute
            </button>
          </div>
        </div>

        {agentResult && (
          <div className="space-y-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
            <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
              <span className="font-semibold text-emerald-700 dark:text-emerald-300">
                reward = {agentResult.reward.toFixed(3)}
              </span>
              <span className="text-[#6B6A64] dark:text-[#9E9C94]">
                tools = {agentResult.episode.toolCallsExecuted}
              </span>
              <span className="text-[#6B6A64] dark:text-[#9E9C94]">
                assistant-mask = {agentResult.maskSummary.supervisedTokens}/
                {agentResult.maskSummary.totalTokens} (
                {(agentResult.maskSummary.supervisedRatio * 100).toFixed(0)}%)
              </span>
              <span className="text-[#D97757]">
                adv = [{agentResult.groupAdvantages.map((a) => a.toFixed(2)).join(", ")}]
              </span>
            </div>
            <div className="max-h-32 space-y-1 overflow-y-auto font-mono text-[11px]">
              {agentResult.episode.turns.map((t, i) => (
                <div
                  key={i}
                  className="rounded-lg border border-black/6 bg-white px-2.5 py-1 dark:border-white/8 dark:bg-[#1A1917]"
                >
                  <span className="font-semibold uppercase text-[#D97757]">{t.role}</span>:{" "}
                  <span className="break-words text-[#141413] dark:text-[#F4F3EE]">
                    {t.content}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
