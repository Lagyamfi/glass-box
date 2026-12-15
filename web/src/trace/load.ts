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
}

/** Trace format versions this app reads (0.2 only adds events and fields). */
export const SUPPORTED: string[] = ["glassbox-trace/0.1", "glassbox-trace/0.2"];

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

export async function loadTrace(path: string): Promise<Trace> {
  const t = await fetchJson<Trace>(path);
  if (!SUPPORTED.includes(t.schema ?? "")) throw new Error(`Unsupported trace format: ${t.schema}`);
  return t;
}

export async function loadInternals(trace: Trace): Promise<Internals | null> {
  const a = trace.attachments?.find((x) => x.kind === "internals");
  if (!a) return null;
  const ins = await fetchJson<Internals>(a.path);
  if (ins.schema !== "glassbox-internals/0.1") throw new Error(`Unsupported internals format: ${ins.schema}`);
  return ins;
}

export async function loadVariants(trace: Trace): Promise<Trace[]> {
  const index = await fetchJson<{ traces: IndexEntry[] }>("index.json");
  const entries = index.traces.filter((e) => e.variant?.of === trace.id);
  return Promise.all(entries.map((e) => loadTrace(e.path)));
}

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
