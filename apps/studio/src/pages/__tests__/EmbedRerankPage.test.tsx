import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ModelSnapshot } from "../../runtimeApi";
import {
  EmbedRerankPage,
  buildSimilarityMatrix,
  cosineSimilarity,
} from "../EmbedRerankPage";

function jsonResp(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeModel(id: string, family: string, capabilities: ModelSnapshot["descriptor"]["capabilities"]): ModelSnapshot {
  return {
    descriptor: {
      id,
      family,
      capabilities,
      estimatedBytes: 1_200_000_000,
    },
    state: "ready",
    allocatedBytes: 1_200_000_000,
    activeLeases: 0,
    pinned: false,
  };
}

describe("EmbedRerankPage workbench", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("computes exact cosine similarity and symmetric heatmap matrices", () => {
    expect(cosineSimilarity([1, 0], [1, 0])).toBeCloseTo(1, 6);
    expect(cosineSimilarity([1, 0], [0, 1])).toBeCloseTo(0, 6);
    expect(cosineSimilarity([1, 0], [-1, 0])).toBeCloseTo(-1, 6);

    const mat = buildSimilarityMatrix([
      [1, 0],
      [0, 1],
      [1, 1],
    ]);
    expect(mat.length).toBe(3);
    expect(mat[0][0]).toBe(1);
    expect(mat[0][1]).toBeCloseTo(0, 6);
    expect(mat[0][2]).toBeCloseTo(Math.SQRT1_2, 5);
    expect(mat[2][0]).toBeCloseTo(mat[0][2], 6);
  });

  it("computes batch embeddings with cosine similarity heatmap and switches to Reranker tab", async () => {
    const embedPayloads: Array<Record<string, unknown>> = [];
    const rerankPayloads: Array<Record<string, unknown>> = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/v1/models") {
        return jsonResp({ data: [] });
      }
      if (url === "/v1/embeddings" && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        embedPayloads.push(body);
        return jsonResp({
          object: "list",
          model: body.model,
          data: [
            { object: "embedding", index: 0, embedding: [1, 0, 0] },
            { object: "embedding", index: 1, embedding: [0.8, 0.6, 0] },
            { object: "embedding", index: 2, embedding: [0, 0, 1] },
          ],
          usage: { prompt_tokens: 24, total_tokens: 24 },
        });
      }
      if (url === "/v1/rerank" && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        rerankPayloads.push(body);
        return jsonResp({
          id: "rerank-test-01",
          model: body.model,
          results: [
            {
              index: 2,
              relevance_score: 0.9625,
              document: { text: "Rust single-binary GPU runtime" },
            },
            {
              index: 0,
              relevance_score: 0.145,
              document: { text: "Sourdough bread fermentation" },
            },
          ],
          usage: { total_tokens: 48 },
        });
      }
      return jsonResp({});
    });

    const models = [
      makeModel("embeddinggemma-2", "embedding-gemma2", ["embed"]),
      makeModel("Qwen/Qwen3-Embedding-0.6B", "qwen3-embedding", ["embed"]),
      makeModel("qwen3-reranker", "qwen3-reranker", ["embed", "rerank"]),
    ];

    render(<EmbedRerankPage models={models} onModelActivity={() => {}} />);

    // 1. Embeddings tab
    const embedInput = screen.getByLabelText("Batch Inputs");
    fireEvent.change(embedInput, {
      target: { value: "Metal kernel\nCUDA kernel\nEspresso roast" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Compute Embeddings/ }));

    await waitFor(() => {
      expect(embedPayloads.length).toBe(1);
    });
    expect(embedPayloads[0].model).toBe("embeddinggemma-2");
    expect(embedPayloads[0].input).toEqual(["Metal kernel", "CUDA kernel", "Espresso roast"]);

    await waitFor(() => {
      expect(screen.getByText("3d")).toBeTruthy();
      expect(
        screen.getByRole("table", { name: "Pairwise Cosine Similarity Heatmap" }),
      ).toBeTruthy();
    });
    expect(screen.getAllByText("0.800").length).toBeGreaterThanOrEqual(2);

    // 2. Switch to Reranker tab
    fireEvent.click(screen.getByRole("tab", { name: /Reranker/ }));

    // Use Bulk Paste to replace candidate docs cleanly
    fireEvent.click(screen.getByRole("button", { name: /Bulk Paste/ }));
    fireEvent.change(screen.getByLabelText("Bulk paste documents"), {
      target: {
        value:
          "Sourdough bread fermentation\nAfternoon coastal weather\nRust single-binary GPU runtime",
      },
    });
    fireEvent.click(screen.getByRole("button", { name: "Replace All" }));

    fireEvent.change(screen.getByLabelText("top_n"), { target: { value: "2" } });
    fireEvent.click(screen.getByRole("button", { name: /Rerank Documents/ }));

    await waitFor(() => {
      expect(rerankPayloads.length).toBe(1);
    });
    expect(rerankPayloads[0].model).toBe("qwen3-reranker");
    expect(rerankPayloads[0].top_n).toBe(2);
    expect(rerankPayloads[0].documents).toEqual([
      "Sourdough bread fermentation",
      "Afternoon coastal weather",
      "Rust single-binary GPU runtime",
    ]);

    // Verify ranked score bars & original-index delta badges (+2 and -1)
    await waitFor(() => {
      expect(screen.getByText("0.9625")).toBeTruthy();
      expect(screen.getByText("orig #2")).toBeTruthy();
      expect(screen.getByText("+2")).toBeTruthy();
      expect(screen.getByText("orig #0")).toBeTruthy();
      expect(screen.getByText("-1")).toBeTruthy();
    });
  });
});
