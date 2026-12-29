"""Unit & strict wire-contract HTTP tests for the zero-PyTorch Python SDK."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from tensa_sdk import TensaClient, TensaError


class _StrictContractHandler(BaseHTTPRequestHandler):
    """Enforces exact `#[serde(deny_unknown_fields)]` schemas matching `tensa-server`."""

    CREATE_ALLOWED = {
        "model", "quant", "groupSize", "rank", "alpha", "targets", "layerRange",
        "weightDecay", "gradClipNorm", "loraPlus", "optim8bit", "seed", "resumeDir",
    }
    OPTIM_ALLOWED = {"lr", "seq"}
    FB_ALLOWED = {"examples", "loss", "zeroGrad", "seq"}
    SAVE_ALLOWED = {"outDir", "epoch", "dataCursor"}
    LOAD_ALLOWED = {"checkpointDir"}

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, code: int, payload: Any) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/v1/train/openapi.json":
            self._send(200, {"openapi": "3.1.0", "paths": {}})
        else:
            self._send(404, {"error": "not_found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path == "/v1/train/plan":
            self._send(200, {"recommendation": {"method": "full_qat_q4"}})
        elif self.path == "/v1/train/sessions":
            if not set(body).issubset(self.CREATE_ALLOWED) or "model" not in body:
                return self._send(422, {"error": f"invalid CreateSessionRequest keys: {sorted(body)}"})
            self._send(200, {"sessionId": "sess-42"})
        elif self.path == "/v1/train/sessions/sess-42/render":
            self._send(200, {"renderedText": "<|im_start|>user\nhi", "tokenIds": [1, 2], "promptSha256": "abc"})
        elif self.path == "/v1/train/sessions/sess-42/sample":
            if "promptIds" not in body["prompts"][0]:
                return self._send(422, {"error": "PromptInput requires promptIds or prompt"})
            self._send(200, {"weights": "current", "completions": [{"completionIds": [3, 4], "text": "ok"}]})
        elif self.path == "/v1/train/sessions/sess-42/forward":
            self._send(200, {"weights": body["weights"], "results": [{"logprobs": [-0.5, -0.4]}]})
        elif self.path == "/v1/train/sessions/sess-42/forward_backward":
            if not set(body).issubset(self.FB_ALLOWED):
                return self._send(422, {"error": "unknown ForwardBackwardRequest field"})
            loss = body.get("loss", {})
            if loss.get("type") != "linear" or "coeffs" not in loss:
                return self._send(422, {"error": "ForwardBackwardLoss linear requires type+coeffs"})
            self._send(200, {"totalLoss": 0.42, "meanNll": 0.42, "replayed": False})
        elif self.path == "/v1/train/sessions/sess-42/optim_step":
            if not set(body).issubset(self.OPTIM_ALLOWED) or "lr" not in body:
                return self._send(422, {"error": "OptimStepRequest requires lr and only allows lr/seq"})
            self._send(200, {"step": 1, "lr": body["lr"], "gradNorm": 0.8})
        elif self.path == "/v1/train/sessions/sess-42/save_state":
            if not set(body).issubset(self.SAVE_ALLOWED) or "outDir" not in body:
                return self._send(422, {"error": "SaveStateRequest requires outDir"})
            self._send(200, {"outDir": body["outDir"], "step": 1})
        elif self.path == "/v1/train/sessions/sess-42/load_state":
            if set(body) != self.LOAD_ALLOWED:
                return self._send(422, {"error": "LoadStateRequest requires checkpointDir"})
            self._send(200, {"step": 1})
        elif self.path == "/v1/train/sessions/sess-42/export":
            self._send(200, {"outDir": body["outDir"]})
        elif self.path == "/v1/train/artifacts/verify":
            if body.get("artifactDir") == "/bad":
                self._send(422, {"error": "checksum_mismatch"})
            else:
                self._send(200, {"verified": True, "probeVerified": True})
        else:
            self._send(404, {"error": "not_found"})

    def do_DELETE(self) -> None:
        self._send(200, {"closed": True})


class TestTensaPythonSdk(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = HTTPServer(("127.0.0.1", 0), _StrictContractHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_strict_dto_wire_contract(self) -> None:
        client = TensaClient(f"http://127.0.0.1:{self.port}")
        self.assertEqual(client.openapi()["openapi"], "3.1.0")
        plan = client.plan(num_examples=500, deployment="edge_q4", local_vram_gib=16)
        self.assertEqual(plan["recommendation"]["method"], "full_qat_q4")

        with client.create_session(model="qwen3-0.6b") as sess:
            r = sess.render([{"role": "user", "content": "hi"}])
            self.assertEqual(r["promptSha256"], "abc")
            s = sess.sample([{"promptIds": r["tokenIds"]}], n=1, max_new_tokens=8)
            self.assertEqual(len(s["completions"]), 1)
            fwd = sess.forward([{"inputIds": [1, 2], "targets": [-100, 3]}], weights="base")
            self.assertEqual(len(fwd["results"]), 1)
            fb = sess.forward_backward(
                [{"inputIds": [1, 2], "targets": [-100, 3]}],
                loss={"type": "linear", "coeffs": [[0.0, -1.0]]},
                zero_grad=True,
            )
            self.assertAlmostEqual(fb["meanNll"], 0.42)
            step = sess.optim_step(1.5e-4, seq=1)
            self.assertEqual(step["step"], 1)
            sess.save_state("/tmp/ckpt", epoch=1, data_cursor=4)
            sess.load_state("/tmp/ckpt")
            sess.export("/tmp/out", prompt_digest=r["promptSha256"])

        self.assertTrue(client.verify_artifact("/tmp/out")["verified"])
        with self.assertRaises(TensaError) as ctx:
            client.verify_artifact("/bad")
        self.assertEqual(ctx.exception.status, 422)


if __name__ == "__main__":
    unittest.main()
