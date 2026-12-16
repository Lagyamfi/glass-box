/* The story's chapters and the order of its steps. Step ids are also the addresses (#<id>). */
export interface Chapter { id: string; title: string; steps: string[] }

export const CHAPTERS: Chapter[] = [
  { id: "sent", title: "What’s sent", steps: ["the-chat", "whats-sent", "tokens"] },
  { id: "model", title: "The model", steps: ["the-guess", "word-by-word"] },
  { id: "loop", title: "The app’s loop", steps: ["tool-call", "the-answer", "no-memory", "context-window"] },
  { id: "inside", title: "Inside the model", steps: ["layer-by-layer", "where-it-looked", "what-if", "your-turn"] },
  { id: "recap", title: "Recap", steps: ["recap"] },
];

export const STEP_IDS: string[] = CHAPTERS.flatMap((c) => c.steps);
export const chapterOf = (step: string) => CHAPTERS.find((c) => c.steps.includes(step)) ?? CHAPTERS[0];

/** Where a step's idea can be seen in a recorded run. */
export interface RunLink { label: string; trace: string; event?: string }

export const RUN_LINKS: Record<string, RunLink[]> = {
  "whats-sent": [{ label: "This document in the run, with every later one", trace: "accra-umbrella.json", event: "m1" }],
  "tool-call": [
    { label: "This tool call in the run, step by step", trace: "accra-umbrella.json", event: "tc1" },
    { label: "The same tool served over MCP: the messages between app and server", trace: "mcp-weather.json", event: "d1" },
  ],
  "the-answer": [{ label: "This model call in the run: what changed in the document, and inside the model", trace: "accra-umbrella.json", event: "m2" }],
  "no-memory": [
    { label: "These four calls, with what changed between them", trace: "accra-umbrella.json", event: "m3" },
    { label: "Memory across two sessions: the one note the app carried over", trace: "memory-kumasi.json", event: "mr2" },
    { label: "What if the user never asks to be remembered", trace: "memory-kumasi--not-asked.json", event: "tc2" },
  ],
  "context-window": [
    { label: "A chat that outgrows its budget: the app summarises, and a fact is lost", trace: "trip-compaction.json", event: "c1" },
    { label: "What if the app drops old messages instead", trace: "trip-compaction--truncate.json", event: "c1" },
  ],
};
