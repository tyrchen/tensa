import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { TensaClient } from "../dist/index.js";

const CREATE_ALLOWED = new Set([
  "model", "quant", "groupSize", "rank", "alpha", "targets", "layerRange",
  "weightDecay", "gradClipNorm", "loraPlus", "optim8bit", "seed", "resumeDir",
]);

test("TensaClient & TrainerSession strict DTO wire contract", async () => {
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
        for (const k of Object.keys(body)) {
          if (!CREATE_ALLOWED.has(k)) return send(422, { error: `unknown field ${k}` });
        }
        return send(200, { sessionId: "ts-1" });
      }
      if (req.method === "POST" && req.url === "/v1/train/sessions/ts-1/render") {
        return send(200, { sessionId: "ts-1", renderedText: "ok", tokenIds: [1, 2], promptSha256: "xyz", chatTemplateSourceSha256: "a", renderSha256: "b" });
      }
      if (req.method === "POST" && req.url === "/v1/train/sessions/ts-1/sample") {
        if (!body.prompts?.[0]?.promptIds) return send(422, { error: "missing promptIds" });
        return send(200, { weights: "current", completions: [{ completionIds: [3], text: "hi" }] });
      }
      if (req.method === "POST" && req.url === "/v1/train/sessions/ts-1/forward_backward") {
        if (body.loss?.type !== "linear" || !Array.isArray(body.loss?.coeffs)) {
          return send(422, { error: "bad linear loss" });
        }
        return send(200, { meanNll: 0.33, replayed: false });
      }
      if (req.method === "POST" && req.url === "/v1/train/sessions/ts-1/optim_step") {
        if (typeof body.lr !== "number") return send(422, { error: "missing lr" });
        return send(200, { step: 1, lr: body.lr });
      }
      if (req.method === "POST" && req.url === "/v1/train/sessions/ts-1/save_state") {
        if (typeof body.outDir !== "string") return send(422, { error: "missing outDir" });
        return send(200, { outDir: body.outDir });
      }
      if (req.method === "POST" && req.url === "/v1/train/sessions/ts-1/load_state") {
        if (typeof body.checkpointDir !== "string") return send(422, { error: "missing checkpointDir" });
        return send(200, { step: 1 });
      }
      if (req.method === "POST" && req.url === "/v1/train/sessions/ts-1/export") {
        return send(200, { outDir: body.outDir });
      }
      if (req.method === "DELETE" && req.url === "/v1/train/sessions/ts-1") {
        return send(200, { closed: true });
      }
      if (req.method === "POST" && req.url === "/v1/train/artifacts/verify") {
        return send(200, { verified: true, probeVerified: true, filesChecked: 2, legacyCompat: false, tokenizerVerified: true });
      }
      return send(404, { error: "not_found" });
    });
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const client = new TensaClient({ baseUrl: `http://127.0.0.1:${port}` });
  try {
    const spec = await client.openapi();
    assert.equal(spec.openapi, "3.1.0");
    const sess = await client.createSession({ model: "qwen3-0.6b", quant: "q4", rank: 16 });
    const ren = await sess.render([{ role: "user", content: "hi" }]);
    assert.equal(ren.promptSha256, "xyz");
    const samp = await sess.sample({ prompts: [{ promptIds: ren.tokenIds }], n: 1 });
    assert.equal(samp.completions.length, 1);
    const fb = await sess.forwardBackward(
      [{ inputIds: [1, 2], targets: [-100, 3] }],
      { loss: { type: "linear", coeffs: [[0, -1]] }, zeroGrad: true },
    );
    assert.equal(fb.meanNll, 0.33);
    const st = await sess.optimStep(1.5e-4, { seq: 1 });
    assert.equal(st.step, 1);
    await sess.saveState("/tmp/ckpt");
    await sess.loadState("/tmp/ckpt");
    await sess.export("/tmp/out", ren.promptSha256);
    await sess.close();
    const ver = await client.verifyArtifact({ artifactDir: "/tmp/out", strict: true });
    assert.equal(ver.verified, true);
  } finally {
    server.close();
  }
});
