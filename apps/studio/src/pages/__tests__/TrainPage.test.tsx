import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../../App";
import {
  FlywheelLoopTracker,
  Fp8TelemetryPills,
  resolveFlywheelStepIndex,
} from "../../components/train/FlywheelLoopTracker";
import type { FlywheelRunRecord } from "../../trainApi";
import { TrainPage } from "../TrainPage";

function jsonResp(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

class MockEventSource {
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: (() => void) | null = null;
  addEventListener() {}
  close() {}
}

describe("TrainPage FP8 precision selector, FP8 telemetry & FlywheelLoopTracker", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.stubGlobal("EventSource", MockEventSource);
    localStorage.clear();
  });

  it("renders FP8 precision selector in TrainPage and submits precision='fp8' + live FP8 telemetry pills", async () => {
    const submittedJobs: Array<Record<string, unknown>> = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.startsWith("/v1/train/sessions")) {
        return jsonResp({ sessions: [], maxSessions: 2 });
      }
      if (url.startsWith("/v1/train/runs")) {
        return jsonResp({ runs: [] });
      }
      if (url.startsWith("/v1/train/worker/status")) {
        return jsonResp({ workers: [], tasks: [] });
      }
      if (url.startsWith("/v1/train/presets")) {
        return jsonResp({
          presets: [
            {
              id: "qwen3-1.7b",
              repoId: "Qwen/Qwen3-1.7B",
              label: "Qwen3 1.7B",
              params: "1.7B",
              approxVramQ4Gib: 2.2,
              approxDownloadGib: 3.4,
              recommended: true,
              cached: true,
              summary: "Fast local Causal LM",
            },
          ],
          hfTokenConfigured: false,
        });
      }
      if (url.startsWith("/v1/train/preview")) {
        return jsonResp({
          detectedKind: "sft",
          rowCount: 12,
          duplicateCount: 0,
          emptyCount: 0,
          samples: [{ prompt: "Hello", completion: "World" }],
          warnings: [],
          ready: true,
        });
      }
      if (url.startsWith("/v1/train/plan")) {
        return jsonResp({
          recommendation: {
            method: "sft_lora",
            quant: "bf16",
            rank: 16,
            epochs: 3,
            batchSize: 4,
            microBatch: 2,
            lr: 0.0003,
            maxSeqLen: 512,
            optim8bit: true,
            fp8: false,
            estimatedPeakVramBytes: 4_000_000_000,
            computeAdvice: "run_local",
            rationale: "Fits locally",
          },
          computePlan: {
            target: { kind: "local" },
            rationale: "Local GPU",
            minVramGib: 8,
          },
        });
      }
      if (url === "/v1/train/jobs" && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        submittedJobs.push(body);
        return jsonResp(
          {
            jobId: "job_fp8_1",
            status: "running",
            phase: "training",
            phaseDetail: "Pass 1/3 · Step 4/12",
            model: "qwen3-1.7b",
            outDir: "./peft_quick_out",
            quant: "bf16",
            precision: "fp8",
            fp8Telemetry: {
              activePath: "hardware_tensor_core",
              hardwareFp8Supported: true,
              fp8Gemms: 1120,
              fp8EmulatedGemms: 0,
              fp8OverflowCount: 0,
              fp8AmaxMax: 3.456,
            },
            rank: 16,
            epochs: 3,
            currentEpoch: 1,
            step: 4,
            totalSteps: 12,
            progress: 0.33,
            trainNll: 1.12,
            rationale: "FP8 Delayed-Scaling SFT",
            createdAtUnixS: 1_770_000_000,
          },
          201,
        );
      }
      if (url === "/v1/train/jobs") {
        return jsonResp({ jobs: [] });
      }
      if (url === "/v1/train/flywheel/runs") {
        return jsonResp({
          runs: [],
          feedbackSummary: {
            total: 5,
            chat: 5,
            asr: 0,
            decide: 0,
            speech: 0,
            sftReady: 4,
            dpoReady: 2,
          },
        });
      }
      return jsonResp({});
    });

    render(<TrainPage />);

    // Select FP8 Delayed-Scaling precision radio button
    const fp8Option = await screen.findByRole("radio", { name: /FP8 Delayed-Scaling/i });
    fireEvent.click(fp8Option);
    expect(fp8Option).toHaveAttribute("aria-checked", "true");

    // Launch training job
    fireEvent.click(screen.getByRole("button", { name: /Start Auto Fine-Tuning/i }));

    await waitFor(() => {
      expect(submittedJobs.length).toBe(1);
    });
    expect(submittedJobs[0].precision).toBe("fp8");
    expect(submittedJobs[0].fp8).toBe(true);

    // Live FP8 telemetry pills render with HW Tensor Core, GEMMs, amax, and Overflow Guard
    const pills = await screen.findByTestId("fp8-telemetry-pills");
    expect(pills.textContent).toContain("HW Tensor Core");
    expect(pills.textContent).toContain("1,120");
    expect(pills.textContent).toContain("3.456");
    expect(pills.textContent).toContain("Overflow Guard: 0");
  });

  it("drives FlywheelLoopTracker through Promote & Train -> Eval Gate -> Hot-Mount -> Rollback", async () => {
    let runState: FlywheelRunRecord = {
      runId: "fw_demo_1",
      model: "qwen3-1.7b",
      outDir: "./flywheel_runs/flywheel-ft",
      precision: "fp8",
      format: "sft",
      adapterName: "flywheel-ft",
      state: {
        stage: "ready_or_mounted",
        jobId: "job_1",
        artifactDir: "./flywheel_runs/flywheel-ft",
        adapterName: "flywheel-ft",
        mounted: false,
        evalComparison: {
          baselinePassRate: 0.5,
          candidatePassRate: 0.9,
          delta: 0.4,
          gatePassed: true,
          recommendedAction: "hot_mount",
          improvedCases: 4,
          regressedCases: 0,
          totalCases: 10,
          reasons: ["Passed min_pass_rate and zero-regression gate"],
        },
      },
      stageHistory: [
        "feedback_collected",
        "dataset_promoted",
        "training",
        "eval_gating",
        "sealed_artifact",
        "ready_or_mounted",
      ],
      createdAtUnixS: 1_770_000_000,
      updatedAtUnixS: 1_770_000_010,
    };

    const postedUrls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/v1/train/flywheel/runs" && (!init?.method || init.method === "GET")) {
        return jsonResp({
          runs: [runState],
          feedbackSummary: {
            total: 8,
            chat: 8,
            asr: 0,
            decide: 0,
            speech: 0,
            sftReady: 6,
            dpoReady: 3,
          },
        });
      }
      if (url === "/v1/train/flywheel/runs" && init?.method === "POST") {
        postedUrls.push(url);
        return jsonResp(runState, 201);
      }
      if (url === "/v1/train/flywheel/runs/fw_demo_1/mount" && init?.method === "POST") {
        postedUrls.push(url);
        runState = {
          ...runState,
          state: {
            ...(runState.state as Extract<FlywheelRunRecord["state"], { stage: "ready_or_mounted" }>),
            mounted: true,
          },
        };
        return jsonResp(runState);
      }
      if (url === "/v1/train/flywheel/runs/fw_demo_1/rollback" && init?.method === "POST") {
        postedUrls.push(url);
        const cur = runState.state as Extract<
          FlywheelRunRecord["state"],
          { stage: "ready_or_mounted" }
        >;
        runState = {
          ...runState,
          state: {
            ...cur,
            mounted: false,
            evalComparison: {
              ...cur.evalComparison,
              recommendedAction: "rollback",
            },
          },
        };
        return jsonResp(runState);
      }
      return jsonResp({});
    });

    const onOpenChat = vi.fn();
    render(<FlywheelLoopTracker onOpenChat={onOpenChat} />);

    // Eval Gate badge displays baseline -> candidate score diff
    const gateBadge = await screen.findByTestId("flywheel-eval-gate-badge");
    expect(gateBadge.textContent).toContain("Eval Gate PASS");
    expect(gateBadge.textContent).toContain("50% → 90%");
    expect(gateBadge.textContent).toContain("+40.0 pp");

    // Promote & Train button submits to /v1/train/flywheel/runs
    fireEvent.click(screen.getByRole("button", { name: /Promote & Train/i }));
    await waitFor(() => {
      expect(postedUrls).toContain("/v1/train/flywheel/runs");
    });

    // Hot-Mount Adapter button transitions to Mounted + Rollback
    fireEvent.click(screen.getByRole("button", { name: /Hot-Mount Adapter/i }));
    await waitFor(() => {
      expect(screen.getByText(/Mounted: lora:flywheel-ft/)).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("button", { name: /Chat Live/i }));
    expect(onOpenChat).toHaveBeenCalledWith("lora:flywheel-ft");

    // Rollback unmounts cleanly
    fireEvent.click(screen.getByRole("button", { name: /Rollback/i }));
    await waitFor(() => {
      expect(postedUrls).toContain("/v1/train/flywheel/runs/fw_demo_1/rollback");
    });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Hot-Mount Adapter/i })).toBeTruthy();
    });
  });

  it("maps FlywheelStage indices accurately and renders Emulated FP8 telemetry", () => {
    expect(
      resolveFlywheelStepIndex({
        stage: "feedback_collected",
        feedbackCount: 3,
        sftReady: 2,
        dpoReady: 1,
      }),
    ).toBe(0);
    expect(
      resolveFlywheelStepIndex({
        stage: "training",
        datasetPath: "a.jsonl",
        jobId: "j1",
        precision: "fp8",
        step: 2,
        totalSteps: 10,
        progress: 0.2,
      }),
    ).toBe(2);
    expect(
      resolveFlywheelStepIndex({
        stage: "failed",
        failedStage: "training",
        error: "oom",
      }),
    ).toBe(-1);

    render(
      <Fp8TelemetryPills
        precision="fp8"
        telemetry={{
          activePath: "emulated_dequant",
          hardwareFp8Supported: false,
          fp8Gemms: 0,
          fp8EmulatedGemms: 420,
          fp8OverflowCount: 1,
          fp8AmaxMax: 1.25,
        }}
      />,
    );
    const pills = screen.getByTestId("fp8-telemetry-pills");
    expect(pills.textContent).toContain("Emulated FP8");
    expect(pills.textContent).toContain("420");
    expect(pills.textContent).toContain("Overflow Guard: 1");
  });

  it("surfaces VLM badge, active mounted adapter pill, and flywheel queue count in Chat App", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/health") return jsonResp({ status: "ok" });
      if (url === "/v1/models") {
        return jsonResp({
          data: [
            {
              id: "qwen4-instant",
              tensa: { descriptor: { family: "qwen4", capabilities: ["chat", "vision"] } },
            },
          ],
        });
      }
      if (url === "/v1/states") return jsonResp({ count: 0 });
      if (url.startsWith("/v1/studio/conversations")) {
        return jsonResp({ persistent: false, conversations: [] });
      }
      if (url.startsWith("/v1/studio/settings")) return jsonResp({});
      if (url.startsWith("/v1/train/feedback")) {
        return jsonResp({
          items: [],
          summary: {
            total: 7,
            chat: 7,
            asr: 0,
            decide: 0,
            speech: 0,
            sftReady: 5,
            dpoReady: 2,
          },
        });
      }
      return jsonResp({});
    });

    const onOpenTrain = vi.fn();
    render(
      <App
        mountedAdapter={{
          name: "fp8-prod",
          modelId: "lora:fp8-prod",
          model: "qwen3-1.7b",
          adapterDir: "./out",
          quant: "bf16",
        }}
        onOpenTrain={onOpenTrain}
        onPromoteToTrain={vi.fn()}
      />,
    );

    expect(await screen.findByTestId("vlm-capability-badge")).toHaveTextContent(
      /VLM · Multi-Image/,
    );
    const adapterPill = await screen.findByTestId("active-adapter-pill");
    expect(adapterPill.textContent).toContain("lora:fp8-prod");
    fireEvent.click(screen.getByRole("button", { name: /Train \/ Flywheel/i }));
    expect(onOpenTrain).toHaveBeenCalledTimes(1);

    const queuePill = await screen.findByTestId("chat-flywheel-queue-indicator");
    expect(queuePill.textContent).toContain("Flywheel: 7");
    expect(queuePill.textContent).toContain("SFT (5)");
    expect(queuePill.textContent).toContain("DPO (2)");
  });
});
