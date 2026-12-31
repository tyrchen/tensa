import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ModelSnapshot, ModelState } from "../../runtimeApi";
import { MusicPage } from "../MusicPage";

function jsonResp(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeModel(id: string, family: string, state: ModelState = "unloaded"): ModelSnapshot {
  return {
    descriptor: {
      id,
      family,
      capabilities: ["music"],
      estimatedBytes: 3_500_000_000,
    },
    state,
    allocatedBytes: state === "ready" ? 3_500_000_000 : 0,
    activeLeases: 0,
    pinned: false,
  };
}

describe("MusicPage multi-model GroovaMusic support", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("switches between ACE-Music and GroovaMusic and submits Groova-specific CFM parameters", async () => {
    const submittedPayloads: Array<Record<string, unknown>> = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/v1/music/presets") {
        return jsonResp({ presets: [] });
      }
      if (url === "/v1/music/library") {
        return jsonResp({ songs: [] });
      }
      if (url.startsWith("/v1/artifacts")) {
        return jsonResp({ artifacts: [] });
      }
      if (url === "/v1/music/generations" && init?.method === "POST") {
        submittedPayloads.push(JSON.parse(String(init.body)) as Record<string, unknown>);
        return jsonResp(
          {
            id: "job_groova_1",
            capability: "music",
            modelId: "groova-music",
            state: "queued",
            progress: 0,
            stage: "queued",
            createdAtUnixS: 1,
            updatedAtUnixS: 1,
          },
          202,
        );
      }
      return jsonResp({});
    });

    const models = [
      makeModel("ace-music-v1-flash", "ace-music", "unloaded"),
      makeModel("groova-music", "groova-music", "unloaded"),
    ];

    render(<MusicPage models={models} onModelActivity={() => {}} />);

    // Initially defaults to first registered music model (ACE-Music)
    expect(screen.getByText("ACE-Music Studio")).toBeTruthy();

    // Switch selector to groova-music
    const select = screen.getByLabelText("Music Model") as HTMLSelectElement;
    fireEvent.change(select, { target: { value: "groova-music" } });

    expect(screen.getByText("GroovaMusic Studio")).toBeTruthy();
    expect(screen.getAllByText(/inclusionAI\/GroovaMusic/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("2. FlowHead DiT")).toBeTruthy();

    // Select Fast AB2 preset (14 steps, AB2 solver, 70% CFG interval, cache=1) and submit
    fireEvent.click(screen.getByText(/Fast AB2/));
    fireEvent.click(screen.getByText(/Compose Music/));

    await waitFor(() => {
      expect(submittedPayloads.length).toBe(1);
    });
    const submittedPayload = submittedPayloads[0];
    expect(submittedPayload.model).toBe("groova-music");
    expect(submittedPayload.inferenceTimesteps).toBe(14);
    expect(submittedPayload.odeSolver).toBe("ab2");
    expect(submittedPayload.cfgEndRatio).toBe(0.7);
    expect(submittedPayload.ditCacheStride).toBe(1);
    expect(submittedPayload.cfgValue).toBe(1.5);
    expect(submittedPayload.bpm).toBeUndefined();
    expect(submittedPayload.mode).toBeUndefined();
  });
});
