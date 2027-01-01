import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ModelSnapshot, ModelState } from "../../runtimeApi";
import { ImagePage, detectImageEngine } from "../ImagePage";

const TINY_PNG_B64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

function jsonResp(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeImageModel(id: string, family: string, state: ModelState = "unloaded"): ModelSnapshot {
  return {
    descriptor: {
      id,
      family,
      capabilities: ["image"],
      estimatedBytes: 12_000_000_000,
    },
    state,
    allocatedBytes: state === "ready" ? 12_000_000_000 : 0,
    activeLeases: 0,
    pinned: false,
  };
}

describe("ImagePage workbench", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("detects Z-Image vs FLUX engines accurately", () => {
    expect(detectImageEngine("Tongyi-MAI/Z-Image-Turbo")).toBe("z-image-turbo");
    expect(detectImageEngine("z-image-turbo")).toBe("z-image-turbo");
    expect(detectImageEngine("flux-schnell")).toBe("flux-schnell");
  });

  it("submits Z-Image-Turbo and FLUX.1-schnell + LoRA payloads and supports zoom & side-by-side comparison", async () => {
    const submitted: Array<Record<string, unknown>> = [];
    const onActivity = vi.fn();

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/v1/models") {
        return jsonResp({
          data: [
            {
              id: "Tongyi-MAI/Z-Image-Turbo",
              tensa: { descriptor: { family: "z-image-turbo", capabilities: ["image"] } },
            },
            {
              id: "flux-schnell",
              tensa: { descriptor: { family: "flux-schnell", capabilities: ["image"] } },
            },
          ],
        });
      }
      if (url === "/v1/images/generations" && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        submitted.push(body);
        const engine = String(body.model).includes("Z-Image") ? "z-image-turbo" : "flux-schnell";
        return jsonResp({
          created: 1_770_000_000,
          model: body.model,
          engine,
          activeLoras: Array.isArray(body.loras) ? body.loras.length : 0,
          data: [{ b64_json: TINY_PNG_B64, seed: body.seed }],
        });
      }
      return jsonResp({});
    });

    const models = [
      makeImageModel("Tongyi-MAI/Z-Image-Turbo", "z-image-turbo", "ready"),
      makeImageModel("flux-schnell", "flux-schnell", "unloaded"),
    ];

    render(<ImagePage models={models} onModelActivity={onActivity} />);

    // Default selects Z-Image-Turbo with 8 steps
    const modelSelect = screen.getByLabelText("Image Model") as HTMLSelectElement;
    expect(modelSelect.value).toBe("Tongyi-MAI/Z-Image-Turbo");

    // Pick 1024x576 aspect ratio, guidance 3.5, negative prompt, and generate
    fireEvent.click(screen.getByText("1024×576"));
    fireEvent.change(screen.getByLabelText("Guidance Scale"), { target: { value: "3.5" } });
    fireEvent.change(screen.getByPlaceholderText(/Things to avoid/), {
      target: { value: "blurry, watermark" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Generate Image/ }));

    await waitFor(() => {
      expect(submitted.length).toBe(1);
    });
    expect(submitted[0].model).toBe("Tongyi-MAI/Z-Image-Turbo");
    expect(submitted[0].size).toBe("1024x576");
    expect(submitted[0].steps).toBe(8);
    expect(submitted[0].guidance_scale).toBe(3.5);
    expect(submitted[0].negative_prompt).toBe("blurry, watermark");
    expect(onActivity).toHaveBeenCalledTimes(1);

    // Switch to FLUX.1-schnell, attach a LoRA, and generate a second image
    fireEvent.change(modelSelect, { target: { value: "flux-schnell" } });
    fireEvent.click(screen.getByRole("button", { name: /Add LoRA/ }));
    fireEvent.change(screen.getByLabelText("LoRA Path 1"), {
      target: { value: "/tmp/film.safetensors" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Generate Image/ }));

    await waitFor(() => {
      expect(submitted.length).toBe(2);
    });
    expect(submitted[1].model).toBe("flux-schnell");
    expect(submitted[1].steps).toBe(4);
    expect(submitted[1].guidance_scale).toBeUndefined();
    expect(submitted[1].loras).toEqual([{ path: "/tmp/film.safetensors", scale: 0.8 }]);

    // Gallery now has 2 images: open Side-by-Side Compare and Zoom modal
    await waitFor(() => {
      expect(screen.getByText("Gallery (2)")).toBeTruthy();
    });
    fireEvent.click(screen.getByRole("button", { name: /Side-by-Side Compare/ }));
    expect(screen.getByText("Side-by-Side Comparison")).toBeTruthy();

    // Click an image to open zoom dialog
    const images = screen.getAllByRole("img");
    fireEvent.click(images[0]);
    expect(screen.getByRole("dialog", { name: "Zoomed image preview" })).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Close zoom preview"));
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});
