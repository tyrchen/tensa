import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ClosedLoopFlywheelPanel } from "../ClosedLoopFlywheelPanel";
import { EvalArenaPanel } from "../EvalArenaPanel";
import { HardwareTelemetryPanel } from "../HardwareTelemetryPanel";

function jsonResp(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Studio Phase 4 Workbenches", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders ClosedLoopFlywheelPanel full-width, curates snapshot, and enforces gate/force-audit UI", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.startsWith("/v1/studio/flywheel/samples") && (!init?.method || init.method === "GET")) {
        return jsonResp({
          items: [
            {
              id: "fws_1",
              source: "serve",
              modelId: "qwen4-instant",
              statusCode: 200,
              latencyMs: 145,
              score: 0.35,
              verdict: "edited",
              tags: ["billing"],
              prompt: "Double charge on invoice",
              originalOutput: "Contact support",
              idealOutput: '{"category":"billing"}',
              metadata: {},
              createdAtUnixS: 1700000000,
              updatedAtUnixS: 1700000000,
            },
          ],
          summary: {
            total: 1,
            good: 0,
            bad: 0,
            edited: 1,
            lowScoreOrError: 1,
            sftReady: 1,
            dpoReady: 1,
            models: ["qwen4-instant"],
          },
        });
      }
      if (url === "/v1/studio/flywheel/lineage") {
        return jsonResp({
          snapshots: [
            {
              id: "snap_abcdef0123456789",
              name: "prod-flywheel-v1",
              format: "sft",
              itemIds: ["fws_1"],
              recordCount: 1,
              skippedDuplicates: 0,
              sha256Digest: "a".repeat(64),
              jsonlPreview: "{}\n",
              filterSummary: {},
              createdAtUnixS: 1700000001,
            },
          ],
          jobs: [],
          artifacts: [
            {
              artifactId: "fwart_failed01",
              slot: "prod-chat",
              flywheelSnapshotId: "snap_abcdef0123456789",
              trainingJobId: "fwjob_01",
              modelId: "qwen4-instant",
              state: "gate_failed",
              evalGate: {
                passed: false,
                baselineScore: 0.85,
                candidateScore: 0.72,
                deltaVsBaseline: -0.13,
                passRate: 0.7,
                regressions: 2,
                evaluator: "json-suite",
                evaluatedAtUnixS: 1700000002,
              },
              hotMountReady: false,
              createdAtUnixS: 1700000001,
              updatedAtUnixS: 1700000002,
            },
          ],
          activeBySlot: {},
          auditLog: [],
        });
      }
      return jsonResp({});
    });

    const onNotice = vi.fn();
    const onError = vi.fn();
    const { container } = render(
      <ClosedLoopFlywheelPanel onNotice={onNotice} onError={onError} />,
    );

    await waitFor(() => {
      expect(screen.getByText("Double charge on invoice")).toBeInTheDocument();
      expect(screen.getByText("fwart_failed01")).toBeInTheDocument();
      expect(screen.getByText("GATE FAILED")).toBeInTheDocument();
    });

    // Enforce full-width layout (no narrow max-w-5xl / max-w-6xl / max-w-[640px] wrappers)
    expect(container.firstElementChild?.className).toContain("w-full");
    expect(container.innerHTML).not.toMatch(/max-w-(5xl|6xl|\[640px\])/);

    // GateFailed artifact requires Force Promote + audit reason (no standard Promote button)
    expect(screen.queryByText("Promote to Slot")).not.toBeInTheDocument();
    fireEvent.click(screen.getByText("Force Promote (Audit)"));
    const confirmBtn = screen.getByText("Confirm Force Promote") as HTMLButtonElement;
    expect(confirmBtn.disabled).toBe(true);
    fireEvent.change(screen.getByPlaceholderText(/Mandatory force-audit reason/i), {
      target: { value: "INC-99 approved emergency override" },
    });
    expect(confirmBtn.disabled).toBe(false);
    expect(fetchMock).toHaveBeenCalled();
  });

  it("renders EvalArenaPanel side-by-side diffs, regression highlights, and human DPO voting", async () => {
    const runPayload = {
      runId: "arena_123456",
      name: "qwen4-eval",
      baselineModel: "qwen4-base",
      candidateModels: ["qwen4-qat4-v1"],
      regressionThreshold: 0.05,
      summaries: [
        {
          candidateModel: "qwen4-qat4-v1",
          totalCases: 1,
          wins: 0,
          ties: 0,
          losses: 1,
          winRate: 0,
          avgBaselineScore: 0.94,
          avgCandidateScore: 0.45,
          avgScoreDelta: -0.49,
          avgLatencyDeltaMs: -37,
          avgTokPerSecDelta: 47,
          regressionCount: 1,
          regressedCaseIds: ["case-sql-guard"],
        },
      ],
      cases: [
        {
          caseId: "case-sql-guard",
          prompt: "Write parameterized SQL",
          baseline: {
            output: "SELECT id FROM users WHERE id = $1",
            score: 0.94,
            latencyMs: 118,
            tokensPerSec: 91,
          },
          comparisons: [
            {
              candidateModel: "qwen4-qat4-v1",
              metrics: {
                output: "SELECT * FROM users WHERE id = raw",
                score: 0.45,
                latencyMs: 81,
                tokensPerSec: 138,
              },
              scoreDelta: -0.49,
              latencyDeltaMs: -37,
              tokPerSecDelta: 47,
              outcome: "loss",
              isRegression: true,
              diff: [
                { kind: "same", text: "SELECT" },
                { kind: "removed", text: "id" },
                { kind: "added", text: "*" },
              ],
            },
          ],
        },
      ],
      votes: [],
      createdAtUnixS: 1700000000,
    };

    const voteCalls: Array<Record<string, unknown>> = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/v1/studio/arena/runs" && (!init?.method || init.method === "GET")) {
        return jsonResp({
          runs: [
            {
              runId: runPayload.runId,
              name: runPayload.name,
              baselineModel: runPayload.baselineModel,
              candidateModels: runPayload.candidateModels,
              caseCount: 1,
              voteCount: 0,
              summaries: runPayload.summaries,
              createdAtUnixS: runPayload.createdAtUnixS,
            },
          ],
        });
      }
      if (url === "/v1/studio/arena/runs/arena_123456") {
        return jsonResp(runPayload);
      }
      if (url === "/v1/studio/arena/runs/arena_123456/vote" && init?.method === "POST") {
        voteCalls.push(JSON.parse(String(init.body)) as Record<string, unknown>);
        return jsonResp({
          vote: {
            id: "vote_1",
            runId: "arena_123456",
            caseId: "case-sql-guard",
            candidateModel: "qwen4-qat4-v1",
            winner: "baseline",
            exportedSampleId: "fws_exported01",
            createdAtUnixS: 1700000010,
          },
        });
      }
      return jsonResp({});
    });

    const onNotice = vi.fn();
    const onError = vi.fn();
    const { container } = render(<EvalArenaPanel onNotice={onNotice} onError={onError} />);

    await waitFor(() => {
      expect(screen.getByText(/REGRESSION \(-49\.0%\)/)).toBeInTheDocument();
      expect(screen.getByText(/Write parameterized SQL/)).toBeInTheDocument();
    });

    expect(container.firstElementChild?.className).toContain("w-full");
    expect(container.innerHTML).not.toMatch(/max-w-(5xl|6xl|\[640px\])/);

    fireEvent.click(screen.getByRole("button", { name: /^baseline$/i }));
    await waitFor(() => {
      expect(voteCalls.length).toBe(1);
      expect(voteCalls[0]).toMatchObject({
        caseId: "case-sql-guard",
        candidateModel: "qwen4-qat4-v1",
        winner: "baseline",
        exportToFlywheelDpo: true,
      });
    });
  });

  it("renders HardwareTelemetryPanel with Rust-computed bottleneck badge and live sparklines", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/v1/studio/telemetry/runs") {
        return jsonResp({
          runs: [
            {
              runId: "h100-qwen4",
              pointCount: 2,
              latestStep: 2,
              latestTimestampUnixMs: 1700000002000,
              latest: {
                step: 2,
                loss: 0.72,
                gradNorm: 0.41,
                hbmBandwidthGbps: 2950,
                hbmUtilizationPct: 88.5,
                tensorCoreMfuPct: 26.0,
                effectiveNonPadTokenPct: 91.0,
                tokensPerSec: 9200,
                stepTimeMs: 82.0,
                vramUsedMib: 48000,
                vramTotalMib: 81920,
                cudaGraphReplays: 64,
              },
              diagnosis: {
                kind: "hbm_bound",
                badge: "HBM-Bound",
                severity: "warning",
                summary: "HBM utilization is high (88.5%) while Tensor Core MFU remains low (26.0%).",
                recommendation: "Increase arithmetic intensity via fused kernels.",
                triggeredMetrics: {},
              },
            },
          ],
        });
      }
      if (url.startsWith("/v1/studio/telemetry/runs/h100-qwen4")) {
        return jsonResp({
          runId: "h100-qwen4",
          points: [
            {
              step: 1,
              loss: 0.85,
              gradNorm: 0.5,
              hbmBandwidthGbps: 2800,
              hbmUtilizationPct: 85.0,
              tensorCoreMfuPct: 28.0,
              effectiveNonPadTokenPct: 90.0,
              tokensPerSec: 8900,
              stepTimeMs: 85.0,
              vramUsedMib: 47500,
              vramTotalMib: 81920,
              cudaGraphReplays: 32,
            },
            {
              step: 2,
              loss: 0.72,
              gradNorm: 0.41,
              hbmBandwidthGbps: 2950,
              hbmUtilizationPct: 88.5,
              tensorCoreMfuPct: 26.0,
              effectiveNonPadTokenPct: 91.0,
              tokensPerSec: 9200,
              stepTimeMs: 82.0,
              vramUsedMib: 48000,
              vramTotalMib: 81920,
              cudaGraphReplays: 64,
            },
          ],
          diagnosis: {
            kind: "hbm_bound",
            badge: "HBM-Bound",
            severity: "warning",
            summary: "HBM utilization is high (88.5%) while Tensor Core MFU remains low (26.0%).",
            recommendation: "Increase arithmetic intensity via fused kernels.",
            triggeredMetrics: {},
          },
        });
      }
      return jsonResp({});
    });

    const onNotice = vi.fn();
    const onError = vi.fn();
    const { container } = render(
      <HardwareTelemetryPanel onNotice={onNotice} onError={onError} />,
    );

    await waitFor(() => {
      expect(screen.getByText("hbm_bound")).toBeInTheDocument();
      expect(screen.getAllByText("HBM-Bound").length).toBeGreaterThanOrEqual(2);
      expect(screen.getByText(/Increase arithmetic intensity/i)).toBeInTheDocument();
      expect(screen.getByText("2950 GB/s")).toBeInTheDocument();
    });

    expect(container.firstElementChild?.className).toContain("w-full");
    expect(container.innerHTML).not.toMatch(/max-w-(5xl|6xl|\[640px\])/);
    expect(container.querySelectorAll("svg").length).toBeGreaterThanOrEqual(6);
  });

  it("handles legacy/partial hardware telemetry gracefully without crashing", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/v1/studio/telemetry/runs") {
        return jsonResp({
          runs: [
            {
              runId: "legacy-run-01",
              pointCount: 1,
              latestStep: 1,
              latestTimestampUnixMs: 1700000001000,
              latest: { step: 1, loss: 1.42 },
              diagnosis: {
                kind: "telemetry_incomplete",
                badge: "Legacy / Partial Telemetry",
                severity: "info",
                summary: "Hardware efficiency counters were not emitted for this run.",
                recommendation: "Upgrade the training emitter.",
                triggeredMetrics: {},
              },
            },
          ],
        });
      }
      if (url.startsWith("/v1/studio/telemetry/runs/legacy-run-01")) {
        return jsonResp({
          runId: "legacy-run-01",
          points: [{ step: 1, loss: 1.42 }],
          diagnosis: {
            kind: "telemetry_incomplete",
            badge: "Legacy / Partial Telemetry",
            severity: "info",
            summary: "Hardware efficiency counters were not emitted for this run.",
            recommendation: "Upgrade the training emitter.",
            triggeredMetrics: {},
          },
        });
      }
      return jsonResp({});
    });

    const onNotice = vi.fn();
    const onError = vi.fn();
    render(<HardwareTelemetryPanel onNotice={onNotice} onError={onError} />);

    await waitFor(() => {
      expect(screen.getByText("Legacy / Partial Telemetry")).toBeInTheDocument();
      expect(screen.getByText("telemetry_incomplete")).toBeInTheDocument();
    });
  });
});
