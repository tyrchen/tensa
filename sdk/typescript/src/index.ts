/**
 * Zero-dependency TypeScript SDK matching `tensa-server`'s strict `deny_unknown_fields` DTOs
 * (`clade:DES-553` §5).
 */

export interface ChatMessage {
  role: string;
  content: string;
}

export interface SequenceInput {
  inputIds?: number[];
  targets?: number[];
  prompt?: string;
  completion?: string;
  maxSeqLen?: number;
}

export interface PromptInput {
  promptIds?: number[];
  prompt?: string;
}

export type ForwardBackwardLoss =
  | { type: "cross_entropy"; lossWeight?: number }
  | { type: "linear"; coeffs: number[][] };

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
    groupSize?: number;
    rank?: number;
    alpha?: number;
    targets?: string[];
    layerRange?: [number, number];
    weightDecay?: number;
    gradClipNorm?: number;
    loraPlus?: number;
    optim8bit?: boolean;
    seed?: number;
    resumeDir?: string;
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

  forward(examples: SequenceInput[], weights = "current"): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/forward"), { examples, weights });
  }

  forwardBackward(
    examples: SequenceInput[],
    options: { loss?: ForwardBackwardLoss; zeroGrad?: boolean; seq?: number } = {},
  ): Promise<Record<string, unknown>> {
    const seq = options.seq ?? ++this.seq;
    return this.client.request("POST", this.p("/forward_backward"), {
      examples,
      zeroGrad: options.zeroGrad ?? false,
      seq,
      ...(options.loss ? { loss: options.loss } : {}),
    });
  }

  optimStep(lr: number, options: { seq?: number } = {}): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/optim_step"), {
      lr,
      ...(options.seq !== undefined ? { seq: options.seq } : {}),
    });
  }

  sample(input: {
    prompts: PromptInput[];
    n?: number;
    maxNewTokens?: number;
    temperature?: number;
    topK?: number;
    topP?: number;
  }): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/sample"), input);
  }

  snapshot(name: string): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/snapshot"), { name });
  }

  restore(name: string): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/restore"), { name });
  }

  saveState(
    outDir: string,
    options: { epoch?: number; dataCursor?: number } = {},
  ): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/save_state"), {
      outDir,
      epoch: options.epoch ?? 0,
      dataCursor: options.dataCursor ?? 0,
    });
  }

  loadState(checkpointDir: string): Promise<Record<string, unknown>> {
    return this.client.request("POST", this.p("/load_state"), { checkpointDir });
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
