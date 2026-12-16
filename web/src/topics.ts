/* What runs teach. Adding a topic: one entry here; the home page and run pages pick it up. */
export interface Topic { label: string; color: string }

export const TOPICS: Record<string, Topic> = {
  tools: { label: "Tools", color: "var(--c-tool_call)" },
  mcp: { label: "MCP", color: "var(--c-tools)" },
  memory: { label: "Memory", color: "var(--c-system)" },
  context: { label: "Context", color: "var(--c-tool_result)" },
};

export const topicOf = (id?: string | null): Topic =>
  (id && TOPICS[id]) || { label: id ? id[0].toUpperCase() + id.slice(1) : "Other", color: "var(--c-frame)" };

const MODELS: Record<string, string> = { "ibm-granite/granite-4.0-1b": "Granite 4.0 1B", "Qwen/Qwen3-4B": "Qwen3 4B" };
export const modelName = (id: string) => MODELS[id] ?? id.split("/").pop() ?? id;
