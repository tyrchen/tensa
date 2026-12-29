"""Unit & local HTTP integration tests for the zero-PyTorch Python SDK."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from tensa_sdk import TensaClient, TensaError


class _MockTensaHandler(BaseHTTPRequestHandler):
    requests_log: list[tuple[str, str, Any]] = []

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
        self.requests_log.append(("GET", self.path, None))
        if self.path == "/v1/train/openapi.json":
            self._send(200, {"openapi": "3.1.0", "paths": {}})
        elif self.path == "/v1/train/worker/status":
            self._send(200, {"workers": [], "tasks": []})
        else:
            self._send(404, {"error": "not_found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        self.requests_log.append(("POST", self.path, body))
        if self.path == "/v1/train/plan":
            self._send(200, {"recommendation": {"method": "full_qat_q4"}})
        elif self.path == "/v1/train/sessions":
            self._send(200, {"sessionId": "sess-42"})
        elif self.path == "/v1/train/sessions/sess-42/render":
            self._send(200, {"renderedText": "<|im_start|>user\nhi", "tokenIds": [1, 2], "promptSha256": "abc"})
        elif self.path == "/v1/train/sessions/sess-42/forward":
            self._send(200, {"logprobs": [[-0.5, -0.4]]})
        elif self.path == "/v1/train/sessions/sess-42/forward_backward":
            self._send(200, {"loss": 0.42, "seq": body["seq"]})
        elif self.path == "/v1/train/sessions/sess-42/optim_step":
            self._send(200, {"step": 1, "gradNorm": 0.8})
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
        self.requests_log.append(("DELETE", self.path, None))
        self._send(200, {"closed": True})


class TestTensaPythonSdk(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = HTTPServer(("127.0.0.1", 0), _MockTensaHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_full_7_primitive_session_plan_and_verify(self) -> None:
        client = TensaClient(f"http://127.0.0.1:{self.port}")
        self.assertEqual(client.openapi()["openapi"], "3.1.0")
        plan = client.plan(num_examples=500, deployment="edge_q4", local_vram_gib=16)
        self.assertEqual(plan["recommendation"]["method"], "full_qat_q4")

        with client.create_session(model="qwen3-0.6b") as sess:
            r = sess.render([{"role": "user", "content": "hi"}])
            self.assertEqual(r["promptSha256"], "abc")
            fwd = sess.forward([{"inputIds": [1, 2]}], weights="base")
            self.assertEqual(len(fwd["logprobs"]), 1)
            fb = sess.forward_backward([{"inputIds": [1, 2], "coefficients": [0.0, -1.0]}], loss={"kind": "linear"})
            self.assertEqual(fb["seq"], 1)
            step = sess.optim_step()
            self.assertEqual(step["step"], 1)
            sess.export("/tmp/out", prompt_digest=r["promptSha256"])

        self.assertTrue(client.verify_artifact("/tmp/out")["verified"])
        with self.assertRaises(TensaError) as ctx:
            client.verify_artifact("/bad")
        self.assertEqual(ctx.exception.status, 422)


if __name__ == "__main__":
    unittest.main()
