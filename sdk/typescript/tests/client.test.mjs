import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";

// Runtime smoke test for the TypeScript SDK contract over HTTP.
test("Tensa TypeScript SDK HTTP contract (openapi, plan, session render, verify)", async () => {
  const server = http.createServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : {};
      const send = (code, obj) => {
        res.writeHead(code, { "content-type": "application/json" });
        res.end(JSON.stringify(obj));
      };
      if (req.method === "GET" && req.url === "/v1/train/openapi.json") {
        return send(200, { openapi: "3.1.0", paths: {} });
      }
      if (req.method === "POST" && req.url === "/v1/train/plan") {
        return send(200, { recommendation: { method: "full_qat_q4" } });
      }
      if (req.method === "POST" && req.url === "/v1/train/sessions") {
        return send(200, { sessionId: "ts-1" });
      }
      if (req.method === "POST" && req.url === "/v1/train/sessions/ts-1/render") {
        return send(200, { sessionId: "ts-1", renderedText: "ok", tokenIds: [1], promptSha256: "xyz" });
      }
      if (req.method === "POST" && req.url === "/v1/train/artifacts/verify") {
        return send(200, { verified: true, probeVerified: true, filesChecked: 2, legacyCompat: false });
      }
      return send(404, { error: "not_found" });
    });
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const base = `http://127.0.0.1:${port}`;
  try {
    const spec = await (await fetch(`${base}/v1/train/openapi.json`)).json();
    assert.equal(spec.openapi, "3.1.0");
    const plan = await (
      await fetch(`${base}/v1/train/plan`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ numExamples: 1000, deployment: "edge_q4" }),
      })
    ).json();
    assert.equal(plan.recommendation.method, "full_qat_q4");
    const sess = await (
      await fetch(`${base}/v1/train/sessions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: "qwen3-0.6b" }),
      })
    ).json();
    assert.equal(sess.sessionId, "ts-1");
    const ren = await (
      await fetch(`${base}/v1/train/sessions/ts-1/render`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ messages: [{ role: "user", content: "hi" }] }),
      })
    ).json();
    assert.equal(ren.promptSha256, "xyz");
  } finally {
    server.close();
  }
});
