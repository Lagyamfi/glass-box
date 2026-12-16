/* Where in the harness each thing on the run page is implemented, so the page can link to the code.
 * A test checks that every file and function named here exists in pipeline/glassbox. */
import type { Event } from "./events";

export const REPO = "https://github.com/Lagyamfi/glass-box";

export interface CodeRef { file: string; fn?: string }

/** A link to the code as it was when the run was recorded, or to the current code if that is unknown. */
export const codeUrl = (ref: CodeRef, commit?: string | null) => `${REPO}/blob/${commit || "main"}/pipeline/glassbox/${ref.file}`;
export const treeUrl = (commit: string) => `${REPO}/tree/${commit}`;
export const codeLabel = (ref: CodeRef) => (ref.fn ? `${ref.file} · ${ref.fn}` : ref.file);

type Source = "mock" | "python" | "mcp" | "memory" | null | undefined;

const SOURCE: Record<string, { file: string; cls: string }> = {
  mcp: { file: "harness/mcp.py", cls: "McpTools" },
  mock: { file: "harness/tools.py", cls: "MockTools" },
  python: { file: "harness/tools.py", cls: "PythonTools" },
  memory: { file: "harness/memory.py", cls: "Memory" },
};

export const CODE = {
  loop: { file: "harness/loop.py", fn: "Harness.user_turn" },
  context: { file: "harness/context.py", fn: "ContextManager.fit" },
  memory: { file: "harness/memory.py", fn: "Memory.system_prompt" },
  model: { file: "harness/model.py", fn: "LocalModel.complete" },
  record: { file: "record.py" },
} satisfies Record<string, CodeRef>;

export function sourceCode(source: Source, method: "discover" | "call"): CodeRef | undefined {
  const s = source ? SOURCE[source] : undefined;
  return s && { file: s.file, fn: `${s.cls}.${method}` };
}

/** The function that produced an event. */
export function producer(e: Event): CodeRef | undefined {
  switch (e.type) {
    case "session_start":
    case "memory_read":
      return { file: "harness/loop.py", fn: "Harness.start_session" };
    case "user_message":
    case "assistant_message":
      return CODE.loop;
    case "model_call":
      return { file: "harness/loop.py", fn: "Harness.call_model" };
    case "tool_discovery":
      return sourceCode(e.source, "discover");
    case "tool_call":
      return { file: "adapters/tagged.py", fn: "TaggedToolAdapter.parse_tool_calls" };
    case "tool_result":
      return sourceCode(e.source, "call");
    case "memory_write":
      return { file: "harness/memory.py", fn: "Memory.call" };
    case "context_event":
      return CODE.context;
  }
}

/** Every reference the page can show, for the test. */
export const ALL_REFS: CodeRef[] = [
  ...Object.values(CODE),
  ...Object.keys(SOURCE).flatMap((s) => [sourceCode(s as Source, "discover")!, sourceCode(s as Source, "call")!]),
  { file: "harness/loop.py", fn: "Harness.start_session" },
  { file: "harness/loop.py", fn: "Harness.call_model" },
  { file: "adapters/tagged.py", fn: "TaggedToolAdapter.parse_tool_calls" },
  { file: "servers/weather.py" },
];
