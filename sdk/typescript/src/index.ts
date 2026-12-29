/**
 * Zero-dependency TypeScript SDK for Tensa's 7-primitive Trainer API, smart advisor,
 * production trace import, tensa.artifact/1 verification, and pull-based worker queue.
 */

export interface ChatMessage {
  role: string;
  content: string;
}

export interface SmartPlanInput {
  datasetKind?: "sft" | "dpo" | "grpo" | "asr" | "text_corpus";
  numExamples: number;
  p95SeqLen?: number;
  modelParams?: number;
  localVramGib?: number;
  deployment?: "cloud_bf16" | "adapter" | "edge_q4" | "edge_q8";
  hasOnlineTeacher?: boolean;
  hasOfflineTeacherCache?: boolean;
  supportsFp8?: boolean;
  compute?: string;
}

export interface SessionRenderResponse {
  sessionId: string;
  renderedText: string;
  tokenIds: number[];
  chatTemplateSourceSha256: string;
  promptSha256: string;
  renderSha256: string;
  tokenizerSha256?: string;
}

export interface ArtifactVerifyReport {
  verified: boolean;
  legacyCompat: boolean;
  schema?: string;
  kind?: string;
  filesChecked: number;
  probeVerified: boolean;
  tokenizerVerified: boolean;
  warnings?: string[];
}

export class TensaHttpError extends Error {
  constructor(
    public readonly status: number,
    public readonly payload: unknown,
  ) {
    super(`Tensa HTTP ${status}: ${typeof payload === "string" ? payload : JSON.stringify(payload)}`);
    this.name = "TensaHttpError";
  }
}

export class TensaClient {
  readonly baseUrl: string;
  readonly apiKey?: string;

  constructor(options: { baseUrl?: string; apiKey?: string } = {}) {
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:8420").replace(/\/+$/, "");
    this.apiKey = options.apiKey;
  }

  async request<T = unknown>(method: string, path: string, body?: unknown): Promise<T> {
    const headers: Record<string, string> = { Accept: "application/json" };
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
    }
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }
    const resp = await fetch(`${this.baseUrl}${path}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const text = await resp.text();
    let parsed: unknown = {};
    if (text) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = text;
      }
    }
    if (!resp.ok) {
      throw new TensaHttpError(resp.status, parsed);
    }
    return parsed as T;
  }

  openapi(): Promise<Record<string, unknown>> {
    return this.request("GET", "/v1/train/openapi.json");
  }

  plan(input: SmartPlanInput): Promise<Record<string, unknown>> {
    return this.request("POST", "/v1/train/plan", input);
  }

  traceImport(input: {
    inputPath: string;
    outDir: string;
    config?: Record<string, unknown>;
  }): Promise<Record<string, unknown>> {
    return this.request("POST", "/v1/train/trace-import", input);
  }

  verifyArtifact(input: {
    artifactDir: string;
    modelDir?: string;
    strict?: boolean;
  }): Promise<ArtifactVerifyReport> {
    return this.request("POST", "/v1/train/artifacts/verify", input);
  }

  async createSession(input: {
    model: string;
    quant?: "bf16" | "q8" | "q4";
    rank?: number;
    alpha?: number;
    lr?: number;
    optim8bit?: boolean;
  }): Promise<TrainerSession> {
    const res = await this.request<{ sessionId: string } & Record<string, unknown>>(
      "POST",
      "/v1/train/sessions",
      input,
    );
    return new TrainerSession(this, res.sessionId, res);
  }

  workerEnqueue(payload: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.request("POST", "/v1/train/worker/enqueue", payload);
  }

  workerStatus(): Promise<Record<string, unknown>> {
    return this.request("GET", "/v1/train/worker/status");
  }
}

export class TrainerSession {
  private seq = 0;

  constructor(
    private readonly client: TensaClient,
    public readonly sessionId: string,
    public readonly metadata: Record<string, unknown> = {},
  ) {}

  private p(suffix: string): string {
    return `/v1/train/sessions/${encodeURIComponent(this.sessionId)}${suffix}`;
  }

  render(
    messages: ChatMessage[],
    options: { addGenerationPrompt?: boolean; systemPrompt?: string } = {},
  ): Promise<SessionRenderResponse> {
    return this.client.request("POST", this.p("/render"), {
      messages,
      addGenerationPrompt: options.addGenerationPrompt ?? true,
      ...(options.systemPrompt ? { systemPrompt: options.systemPrompt } : {}),
    });
  }

  forward(examples: Record<string, unknown>[], weights = "current"): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/forward"), { examples, weights });
  }

  forwardBackward(
    examples: Record<string, unknown>[],
    options: { loss?: Record<string, unknown>; seq?: number } = {},
  ): Promise<Record<string, unknown>> {
    const seq = options.seq ?? ++this.seq;
    return this.client.request("POST", this.p("/forward_backward"), {
      examples,
      seq,
      ...(options.loss ? { loss: options.loss } : {}),
    });
  }

  optimStep(options: { lr?: number; maxGradNorm?: number } = {}): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/optim_step"), options);
  }

  sample(input: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/sample"), input);
  }

  snapshot(name: string): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/snapshot"), { name });
  }

  restore(name: string): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/restore"), { name });
  }

  saveState(path: string): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/save_state"), { path });
  }

  loadState(path: string): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/load_state"), { path });
  }

  export(outDir: string, promptDigest?: string): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/export"), {
      outDir,
      ...(promptDigest ? { promptDigest } : {}),
    });
  }

  close(): Promise<Record<string, unknown>> {
    return this.client.request("DELETE", this.p(""));
  }
}
