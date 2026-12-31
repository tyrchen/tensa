import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { ModelSnapshot } from "../../../runtimeApi";
import { RealtimePage } from "../../RealtimePage";

function makeModel(id: string, family: string, state: ModelSnapshot["state"] = "ready"): ModelSnapshot {
  return {
    descriptor: {
      id,
      family,
      capabilities: ["realtime"],
      estimated_bytes: 9_000_000_000,
    },
    state,
    memory_bytes: 9_000_000_000,
    active_requests: 0,
    last_used_unix_secs: 0,
    metadata: {},
  } as unknown as ModelSnapshot;
}

describe("RealtimePage", () => {
  it("auto-selects LLaDA3.0-Live workbench when llada3-live model is present", () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ voices: [] }),
      }),
    );
    render(
      <RealtimePage
        models={[makeModel("llada3-live", "llada3-live", "ready")]}
        onModelActivity={() => {}}
      />,
    );
    expect(screen.getByText("Start LLaDA3.0-Live Call")).toBeInTheDocument();
    expect(screen.getByText("Unified S2S Engine")).toBeInTheDocument();
    expect(
      screen.getByText("Speech-to-Speech Clip Test (Audio → Thinker → Talker → 24 kHz Code2Wav)"),
    ).toBeInTheDocument();

    // Switching to Fish Trio renders Fish controls
    fireEvent.click(screen.getByRole("button", { name: /Fish Trio/i }));
    expect(screen.getByText("Start Full-Duplex Call")).toBeInTheDocument();
  });
});
