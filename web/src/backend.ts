/*
 * Where the website gets live model work done. One interface, three interchangeable implementations:
 *
 *   static                      recorded files only (default; no live features)
 *   space:Ghana-NLP/glass-box   a Hugging Face Space running glassbox.serve.space
 *   http:https://host           any container running glassbox.serve.http (e.g. a GPU cluster)
 *
 * Chosen at build time with VITE_GLASSBOX_BACKEND. Both remote shells expose the same operations with the
 * same JSON (the trace formats), so switching hosts is a config change.
 */
import type { Trace } from "./trace/schema.gen";
import type { Ablation, Internals } from "./trace/internals.gen";
import { loadInternals } from "./trace/load";

export interface EngineInfo {
  engine_version: string;
  model: string;
  device: string;
  capabilities: string[];
  limits: Record<string, number>;
}

export interface Backend {
  readonly kind: "static" | "space" | "http";
  readonly label: string;
  readonly live: boolean;
  info(): Promise<EngineInfo | null>;
  record(scenario: unknown, variant?: string): Promise<Trace>;
  internals(trace: Trace, focus?: string[]): Promise<Internals>;
  ablate(trace: Trace, callId: string, step: number): Promise<Ablation>;
}

export class BackendError extends Error {}

export type BackendSpec = { kind: "static" } | { kind: "space"; space: string } | { kind: "http"; url: string };

export function parseBackendSpec(spec: string | undefined): BackendSpec {
  const s = (spec ?? "").trim();
  if (!s || s === "static") return { kind: "static" };
  if (s.startsWith("space:")) {
    const space = s.slice(6);
    if (!/^[\w.-]+\/[\w.-]+$/.test(space)) throw new BackendError(`Bad Space id: ${space}`);
    return { kind: "space", space };
  }
  if (s.startsWith("http:")) {
    const url = s.slice(5).replace(/\/+$/, "");
    if (!/^https?:\/\//.test(url)) throw new BackendError(`Bad backend URL: ${url}`);
    return { kind: "http", url };
  }
  throw new BackendError(`Unknown backend "${s}"; use static, space:owner/name or http:https://host`);
}

/** Gradio's public host for a Space: owner/name → https://owner-name.hf.space (lowercase, dots to dashes). */
export function spaceHost(space: string): string {
  return `https://${space.toLowerCase().replace(/[/_.]/g, "-")}.hf.space`;
}

/** Gradio's REST API answers a call with a short server-sent-event stream; return the completed payload. */
export function parseGradioEvents(text: string): unknown[] {
  let event = "";
  for (const line of text.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) {
      const data = line.slice(5).trim();
      if (event === "complete") return JSON.parse(data);
      if (event === "error") throw new BackendError(data && data !== "null" ? data : "The engine reported an error.");
    }
  }
  throw new BackendError("The engine closed the connection without a result.");
}

class StaticBackend implements Backend {
  readonly kind = "static" as const;
  readonly label = "recorded runs";
  readonly live = false;
  async info() { return null; }
  async record(): Promise<Trace> { throw new BackendError("Live recording needs an engine backend."); }
  async internals(trace: Trace): Promise<Internals> {
    const ins = await loadInternals(trace);
    if (!ins) throw new BackendError("No recorded internals for this trace.");
    return ins;
  }
  async ablate(): Promise<Ablation> { throw new BackendError("Live ablation needs an engine backend."); }
}

class HttpBackend implements Backend {
  readonly kind = "http" as const;
  readonly live = true;
  constructor(private url: string) {}
  get label() { return new URL(this.url).host; }
  private async post<T>(path: string, body: unknown): Promise<T> {
    const r = await fetch(`${this.url}${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new BackendError(`${r.status}: ${(await r.text()).slice(0, 300)}`);
    return r.json() as Promise<T>;
  }
  async info() {
    const r = await fetch(`${this.url}/v1/info`);
    if (!r.ok) throw new BackendError(`${r.status}`);
    return (await r.json()) as EngineInfo;
  }
  record(scenario: unknown, variant?: string) { return this.post<Trace>("/v1/record", { scenario, variant }); }
  internals(trace: Trace, focus: string[] = []) { return this.post<Internals>("/v1/internals", { trace, focus }); }
  ablate(trace: Trace, callId: string, step: number) { return this.post<Ablation>("/v1/ablate", { trace, call_id: callId, step }); }
}

class SpaceBackend implements Backend {
  readonly kind = "space" as const;
  readonly live = true;
  private host: string;
  constructor(private space: string) { this.host = spaceHost(space); }
  get label() { return `Hugging Face Space ${this.space}`; }
  private async call(api: string, data: unknown[]): Promise<string> {
    const start = await fetch(`${this.host}/gradio_api/call/${api}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ data }),
    });
    if (!start.ok) throw new BackendError(`${start.status}: ${(await start.text()).slice(0, 300)}`);
    const { event_id } = (await start.json()) as { event_id: string };
    const res = await fetch(`${this.host}/gradio_api/call/${api}/${event_id}`);
    const [out] = parseGradioEvents(await res.text());
    return out as string;
  }
  async info() { return JSON.parse(await this.call("info", [])) as EngineInfo; }
  async record(scenario: unknown, variant = "") { return JSON.parse(await this.call("record", [JSON.stringify(scenario), variant])) as Trace; }
  async internals(trace: Trace, focus: string[] = []) {
    return JSON.parse(await this.call("internals", [JSON.stringify(trace), focus.join(",")])) as Internals;
  }
  async ablate(trace: Trace, callId: string, step: number) {
    return JSON.parse(await this.call("ablate", [JSON.stringify(trace), callId, step])) as Ablation;
  }
}

export function createBackend(spec: BackendSpec = parseBackendSpec(import.meta.env.VITE_GLASSBOX_BACKEND)): Backend {
  switch (spec.kind) {
    case "static": return new StaticBackend();
    case "space": return new SpaceBackend(spec.space);
    case "http": return new HttpBackend(spec.url);
  }
}
