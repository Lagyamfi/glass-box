/* Loading traces, their attachments and variants. Each file is fetched once and cached. */
import { useEffect, useState } from "react";
import type { Trace } from "./schema.gen";
import type { Internals } from "./internals.gen";

export const TRACES_BASE = `${import.meta.env.BASE_URL}traces/`;

export interface IndexEntry {
  id: string;
  title: string;
  path: string;
  fidelity: 0 | 1 | 2;
  model: string;
  variant?: { of: string; change: string; key: string };
  attachments: { kind: "internals"; path: string; description?: string }[];
  topic?: string | null;
  /** The run's first "what to notice" line. */
  notice?: string | null;
  created?: string;
  model_calls?: number;
  sessions?: number;
  context?: { kind: "none" | "truncate" | "compact"; budget?: number } | null;
  memory?: boolean;
  tool_sources?: string[];
}

export const loadIndex = () => fetchJson<{ traces: IndexEntry[] }>("index.json").then((i) => i.traces);

/** Trace format versions this app reads (0.2 only adds events and fields). */
export const SUPPORTED: string[] = ["glassbox-trace/0.1", "glassbox-trace/0.2", "glassbox-trace/0.3"];

const cache = new Map<string, Promise<unknown>>();

export function fetchJson<T>(path: string): Promise<T> {
  if (!cache.has(path)) {
    cache.set(path, fetch(TRACES_BASE + path).then((r) => {
      if (!r.ok) throw new Error(`Could not load ${path} (${r.status})`);
      return r.json();
    }));
  }
  return cache.get(path) as Promise<T>;
}

/** A trace file the visitor opened. It stays in this tab's memory and is never uploaded. */
let local: Trace | null = null;
export const LOCAL = "local";

export async function openLocalTrace(file: File): Promise<Trace> {
  let t: Trace;
  try {
    t = JSON.parse(await file.text()) as Trace;
  } catch {
    throw new Error(`${file.name} is not a JSON file.`);
  }
  if (!SUPPORTED.includes(t?.schema ?? "") || !Array.isArray(t.events))
    throw new Error(`${file.name} is not a Glass Box trace (expected "schema": "${SUPPORTED[SUPPORTED.length - 1]}").`);
  local = t;
  return t;
}

export async function loadTrace(path: string): Promise<Trace> {
  if (path === LOCAL) {
    if (!local) throw new Error("That run was a file opened in another tab or before a reload. Open the file again from the home page.");
    return local;
  }
  const t = await fetchJson<Trace>(path);
  if (!SUPPORTED.includes(t.schema ?? "")) throw new Error(`Unsupported trace format: ${t.schema}`);
  return t;
}

export async function loadInternals(trace: Trace): Promise<Internals | null> {
  const a = trace.attachments?.find((x) => x.kind === "internals");
  if (!a || trace === local) return null; // an opened file's sidecar is not available to the page
  const ins = await fetchJson<Internals>(a.path);
  if (ins.schema !== "glassbox-internals/0.1") throw new Error(`Unsupported internals format: ${ins.schema}`);
  return ins;
}

export async function loadVariants(trace: Trace): Promise<Trace[]> {
  if (trace === local) return [];
  const index = await fetchJson<{ traces: IndexEntry[] }>("index.json");
  const entries = index.traces.filter((e) => e.variant?.of === trace.id);
  return Promise.all(entries.map((e) => loadTrace(e.path)));
}

export interface Member { path: string; trace: Trace }

/** A run with its "what if" variants, the original first. Empty for an opened file or a run not in the index. */
export async function loadFamily(trace: Trace, path: string): Promise<Member[]> {
  if (trace === local) return [];
  const index = await loadIndex();
  if (!index.some((e) => e.path === path)) return []; // an archived run is not compared with the current ones
  const baseId = trace.variant?.of ?? trace.id;
  const entries = index.filter((e) => e.id === baseId || e.variant?.of === baseId).sort((x, y) => Number(!!x.variant) - Number(!!y.variant));
  return Promise.all(entries.map(async (e) => ({ path: e.path, trace: e.path === path ? trace : await loadTrace(e.path) })));
}

export const isLocal = (trace: Trace) => trace === local;

/** Run an async loader for a component; returns data, error, or neither while loading. */
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[]): { data?: T; error?: string } {
  const [state, setState] = useState<{ data?: T; error?: string }>({});
  useEffect(() => {
    let live = true;
    fn().then((data) => live && setState({ data }), (e) => live && setState({ error: String(e?.message ?? e) }));
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return state;
}
