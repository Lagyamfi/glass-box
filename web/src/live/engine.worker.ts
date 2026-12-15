/*
 * Runs a Glass Box web model (see pipeline/glassbox/export_web.py) entirely in the visitor's browser.
 * A worker keeps the page responsive while the model loads (~1 GB) and runs.
 *
 * Messages in:  {type: "load", base}            base URL of the model folder (glassbox.json, tokenizer, onnx/)
 *               {type: "run", id, text}         run one forward pass on `text`
 * Messages out: {type: "progress", loaded, total} | {type: "ready", meta, backend}
 *               {type: "result", id, result} | {type: "error", id?, message}
 */
import * as ort from "onnxruntime-web/webgpu";
import * as Transformers from "@huggingface/transformers";
import type { AutoTokenizer } from "@huggingface/transformers";
import { toLiveResult, type GraphOutputs, type WebModelMeta } from "./format";

type Tok = Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;
let session: ort.InferenceSession | null = null;
let tokenizer: Tok | null = null;
let meta: WebModelMeta | null = null;

const post = (m: unknown, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

async function fetchWithProgress(url: string, onBytes: (n: number) => void): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`Could not download ${url} (${res.status})`);
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.length;
    onBytes(value.length);
  }
  const out = new Uint8Array(size);
  let at = 0;
  for (const c of chunks) { out.set(c, at); at += c.length; }
  return out;
}

/**
 * Tokenizer from the model folder (a Hugging Face repo or any URL): fetch its two files and build the class the
 * config names. Simpler and more predictable than transformers.js's path resolution inside a worker.
 */
async function loadTokenizer(root: string): Promise<Tok> {
  const [json, config] = await Promise.all(["tokenizer.json", "tokenizer_config.json"].map(async (f) => {
    const r = await fetch(`${root}/${f}`);
    if (!r.ok) throw new Error(`Could not download ${f} (${r.status})`);
    return r.json();
  }));
  const classes = Transformers as unknown as Record<string, new (j: unknown, c: unknown) => Tok>;
  const Cls = classes[config.tokenizer_class] ?? classes.PreTrainedTokenizer;
  if (!Cls) throw new Error(`Unknown tokenizer class ${config.tokenizer_class}`);
  return new Cls(json, config);
}

async function load(base: string) {
  const root = base.replace(/\/+$/, "");
  meta = (await (await fetch(`${root}/glassbox.json`)).json()) as WebModelMeta;
  tokenizer = await loadTokenizer(root);

  const graphUrl = `${root}/onnx/${meta.graph}`;
  const dataName = meta.data ?? `${meta.graph}_data`;
  const dataUrl = `${root}/onnx/${dataName}`;
  const sizes = await Promise.all([graphUrl, dataUrl].map(async (u) => Number((await fetch(u, { method: "HEAD" })).headers.get("content-length") ?? 0)));
  const total = sizes[0] + sizes[1];
  let loaded = 0;
  const tick = (n: number) => { loaded += n; post({ type: "progress", loaded, total }); };
  const [graph, data] = await Promise.all([fetchWithProgress(graphUrl, tick), fetchWithProgress(dataUrl, tick)]);

  const hasGpu = "gpu" in navigator && !!(await (navigator as unknown as { gpu: { requestAdapter(): Promise<unknown> } }).gpu.requestAdapter());
  const providers = hasGpu ? ["webgpu", "wasm"] : ["wasm"];
  session = await ort.InferenceSession.create(graph, {
    executionProviders: providers,
    externalData: [{ path: dataName, data }],
  });
  post({ type: "ready", meta, backend: hasGpu ? "webgpu" : "wasm" });
}

async function run(id: number, text: string) {
  if (!session || !tokenizer || !meta) throw new Error("Model not loaded");
  const enc = tokenizer(text, { add_special_tokens: false });
  const ids = Array.from(enc.input_ids.data as ArrayLike<bigint | number>, Number);
  if (!ids.length) throw new Error("Type something first.");
  const input = new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);
  const t0 = performance.now();
  const out = await session.run({ input_ids: input });
  const g: GraphOutputs = {
    final_logprobs: out.final_logprobs.data as Float32Array,
    final_ids: Array.from(out.final_ids.data as ArrayLike<bigint | number>, Number),
    lens_logprobs: out.lens_logprobs.data as Float32Array,
    lens_ids: Array.from(out.lens_ids.data as ArrayLike<bigint | number>, Number),
    attention: out.attention.data as Float32Array,
    attention_dims: out.attention.dims as number[],
  };
  const decode = (i: number) => tokenizer!.decode([i]);
  const result = toLiveResult(g, ids, decode, meta);
  post({ type: "result", id, result: { ...result, ms: performance.now() - t0 } });
}

self.onmessage = async (e: MessageEvent) => {
  const m = e.data as { type: string; id?: number; base?: string; text?: string };
  try {
    if (m.type === "load") await load(m.base!);
    else if (m.type === "run") await run(m.id!, m.text!);
  } catch (err) {
    post({ type: "error", id: m.id, message: String((err as Error)?.message ?? err) });
  }
};
