"""Stdlib-only HTTP/SSE client matching `tensa-server`'s strict `deny_unknown_fields` DTOs (`clade:DES-553` §5)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class TensaError(RuntimeError):
    """Error returned by a `tensa serve` HTTP endpoint."""

    def __init__(self, status: int, message: str, payload: Any = None) -> None:
        super().__init__(f"Tensa HTTP {status}: {message}")
        self.status = status
        self.payload = payload


class TensaClient:
    """Zero-dependency HTTP client for Tensa's training, planning, trace import, and artifact APIs."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8420",
        *,
        api_key: str | None = None,
        timeout_secs: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_secs = timeout_secs

    def _request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> Any:
        url = f"{self.base_url}{path}"
        headers = {"Accept": "application/json"}
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_secs) as resp:
                raw = resp.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = raw
            raise TensaError(exc.code, str(parsed), parsed) from exc

    # --- Discovery, Planning, Traces & Artifact Security ---

    def openapi(self) -> dict[str, Any]:
        """Fetches the OpenAPI 3.1.0 schema from `GET /v1/train/openapi.json`."""
        return self._request("GET", "/v1/train/openapi.json")

    def plan(
        self,
        *,
        num_examples: int,
        dataset_kind: str = "sft",
        p95_seq_len: int = 1024,
        model_params: int = 600_000_000,
        local_vram_gib: int = 0,
        deployment: str = "cloud_bf16",
        has_online_teacher: bool = False,
        has_offline_teacher_cache: bool = False,
        supports_fp8: bool = False,
        compute: str = "auto",
    ) -> dict[str, Any]:
        """Runs the smart single-GPU method advisor & compute placement planner."""
        return self._request(
            "POST",
            "/v1/train/plan",
            {
                "datasetKind": dataset_kind,
                "numExamples": num_examples,
                "p95SeqLen": p95_seq_len,
                "modelParams": model_params,
                "localVramGib": local_vram_gib,
                "deployment": deployment,
                "hasOnlineTeacher": has_online_teacher,
                "hasOfflineTeacherCache": has_offline_teacher_cache,
                "supportsFp8": supports_fp8,
                "compute": compute,
            },
        )

    def trace_import(
        self,
        *,
        input_path: str,
        out_dir: str,
        min_rating: float | None = None,
        max_latency_ms: float | None = None,
        eval_fraction: float = 0.1,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Imports OpenAI / `tensa serve` production logs into clean zero-leakage datasets."""
        cfg: dict[str, Any] = {
            "evalFraction": eval_fraction,
            "seed": seed,
            "requireOkStatus": True,
            "rejectSecrets": True,
        }
        if min_rating is not None:
            cfg["minRating"] = min_rating
        if max_latency_ms is not None:
            cfg["maxLatencyMs"] = max_latency_ms
        return self._request(
            "POST",
            "/v1/train/trace-import",
            {"inputPath": input_path, "outDir": out_dir, "config": cfg},
        )

    def verify_artifact(
        self,
        artifact_dir: str,
        *,
        model_dir: str | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Verifies a sealed `tensa.artifact/1` directory (SHA-256, safety, template probe)."""
        payload: dict[str, Any] = {"artifactDir": artifact_dir, "strict": strict}
        if model_dir is not None:
            payload["modelDir"] = model_dir
        return self._request("POST", "/v1/train/artifacts/verify", payload)

    # --- Interactive 7-Primitive Sessions (exact `CreateSessionRequest` DTO) ---

    def create_session(
        self,
        *,
        model: str,
        quant: str = "q4",
        group_size: int = 64,
        rank: int = 16,
        alpha: float | None = None,
        targets: list[str] | None = None,
        layer_range: tuple[int, int] | None = None,
        weight_decay: float = 0.01,
        grad_clip_norm: float = 1.0,
        lora_plus: float = 1.0,
        optim_8bit: bool = True,
        seed: int = 42,
        resume_dir: str | None = None,
    ) -> "TrainerSession":
        """Creates a dedicated GPU training session and returns a [`TrainerSession`] handle."""
        body: dict[str, Any] = {
            "model": model,
            "quant": quant,
            "groupSize": group_size,
            "rank": rank,
            "weightDecay": weight_decay,
            "gradClipNorm": grad_clip_norm,
            "loraPlus": lora_plus,
            "optim8bit": optim_8bit,
            "seed": seed,
        }
        if alpha is not None:
            body["alpha"] = alpha
        if targets is not None:
            body["targets"] = targets
        if layer_range is not None:
            body["layerRange"] = list(layer_range)
        if resume_dir is not None:
            body["resumeDir"] = resume_dir
        res = self._request("POST", "/v1/train/sessions", body)
        return TrainerSession(self, res["sessionId"], res)

    def list_sessions(self) -> list[dict[str, Any]]:
        """Lists active training sessions."""
        res = self._request("GET", "/v1/train/sessions")
        return res.get("sessions", res) if isinstance(res, dict) else res

    # --- Managed Jobs & Pull-Based Worker Queue ---

    def start_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Starts a managed single-GPU training job (`POST /v1/train/jobs`)."""
        return self._request("POST", "/v1/train/jobs", payload)

    def get_job(self, job_id: str) -> dict[str, Any]:
        """Gets status of a managed training job."""
        return self._request("GET", f"/v1/train/jobs/{urllib.parse.quote(job_id, safe='')}")

    def worker_enqueue(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Enqueues a task onto the pull-based single-GPU worker queue."""
        return self._request("POST", "/v1/train/worker/enqueue", payload)

    def worker_status(self) -> dict[str, Any]:
        """Lists registered pull-based workers and queued/leased/parked tasks."""
        return self._request("GET", "/v1/train/worker/status")


class TrainerSession:
    """Handle wrapping all 7 orthogonal `grad`-style primitives plus `/render`."""

    def __init__(
        self, client: TensaClient, session_id: str, metadata: dict[str, Any] | None = None
    ) -> None:
        self.client = client
        self.session_id = session_id
        self.metadata = metadata or {}
        self._seq = 0

    def _path(self, suffix: str) -> str:
        sid = urllib.parse.quote(self.session_id, safe="")
        return f"/v1/train/sessions/{sid}{suffix}"

    def render(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Renders chat messages and returns `renderedText`, `tokenIds`, and SHA-256 fingerprints."""
        body: dict[str, Any] = {
            "messages": messages,
            "addGenerationPrompt": add_generation_prompt,
        }
        if system_prompt is not None:
            body["systemPrompt"] = system_prompt
        return self.client._request("POST", self._path("/render"), body)

    def forward(
        self,
        examples: list[dict[str, Any]],
        *,
        weights: str = "current",
    ) -> dict[str, Any]:
        """Scores per-token logprobs under `weights = 'current' | 'base' | 'snapshot:<name>'`."""
        return self.client._request(
            "POST", self._path("/forward"), {"examples": examples, "weights": weights}
        )

    def forward_backward(
        self,
        examples: list[dict[str, Any]],
        *,
        loss: dict[str, Any] | None = None,
        zero_grad: bool = False,
        seq: int | None = None,
    ) -> dict[str, Any]:
        """Executes forward+backward (`{"type": "cross_entropy"}` or `{"type": "linear", "coeffs": [...]}`)."""
        if seq is None:
            self._seq += 1
            seq = self._seq
        body: dict[str, Any] = {
            "examples": examples,
            "zeroGrad": zero_grad,
            "seq": seq,
        }
        if loss is not None:
            body["loss"] = loss
        return self.client._request("POST", self._path("/forward_backward"), body)

    def optim_step(self, lr: float, *, seq: int | None = None) -> dict[str, Any]:
        """Runs one optimizer step with explicit learning rate `lr`."""
        body: dict[str, Any] = {"lr": lr}
        if seq is not None:
            body["seq"] = seq
        return self.client._request("POST", self._path("/optim_step"), body)

    def sample(
        self,
        prompts: list[dict[str, Any]],
        *,
        n: int = 1,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 0.95,
    ) -> dict[str, Any]:
        """Generates zero-copy KV-cached rollouts returning `completions` with `samplingLogprobs`."""
        return self.client._request(
            "POST",
            self._path("/sample"),
            {
                "prompts": prompts,
                "n": n,
                "maxNewTokens": max_new_tokens,
                "temperature": temperature,
                "topK": top_k,
                "topP": top_p,
            },
        )

    def snapshot(self, name: str) -> dict[str, Any]:
        """Captures an in-memory adapter snapshot."""
        return self.client._request("POST", self._path("/snapshot"), {"name": name})

    def restore(self, name: str) -> dict[str, Any]:
        """Restores an in-memory adapter snapshot."""
        return self.client._request("POST", self._path("/restore"), {"name": name})

    def save_state(self, out_dir: str, *, epoch: int = 0, data_cursor: int = 0) -> dict[str, Any]:
        """Writes an atomic resumable full-state checkpoint to `out_dir`."""
        return self.client._request(
            "POST",
            self._path("/save_state"),
            {"outDir": out_dir, "epoch": epoch, "dataCursor": data_cursor},
        )

    def load_state(self, checkpoint_dir: str) -> dict[str, Any]:
        """Restores an atomic full-state checkpoint from `checkpoint_dir`."""
        return self.client._request(
            "POST", self._path("/load_state"), {"checkpointDir": checkpoint_dir}
        )

    def export(self, out_dir: str, *, prompt_digest: str | None = None) -> dict[str, Any]:
        """Exports a PEFT adapter sealed with `tensa.artifact/1`."""
        body: dict[str, Any] = {"outDir": out_dir}
        if prompt_digest is not None:
            body["promptDigest"] = prompt_digest
        return self.client._request("POST", self._path("/export"), body)

    def close(self) -> dict[str, Any]:
        """Closes the session and releases all GPU VRAM."""
        return self.client._request("DELETE", self._path(""))

    def __enter__(self) -> "TrainerSession":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
