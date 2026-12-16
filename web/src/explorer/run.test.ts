import { readFileSync, readdirSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { Trace } from "../trace/schema.gen";
import { ALL_REFS, producer } from "./code";
import { groupTimeline, recordCommand, runFacts, setupRows, summarise, turnOf, userTurns } from "./run";

const ROOT = new URL("../../../", import.meta.url);
const load = (name: string) => JSON.parse(readFileSync(new URL(`traces/${name}.json`, ROOT), "utf8")) as Trace;
const names = readdirSync(new URL("traces/", ROOT)).filter((f) => f.endsWith(".json") && !f.includes("internals") && f !== "index.json").map((f) => f.replace(".json", ""));

describe("timeline", () => {
  it("keeps every event, in order", () => {
    for (const n of names) {
      const t = load(n);
      const flat = groupTimeline(t.events).flatMap((s) => s.turns.flatMap((x) => x.events.map((e) => e.id)));
      expect(flat, n).toEqual(t.events.map((e) => e.id));
    }
  });

  it("starts a turn at each user message and a section at each session", () => {
    const g = groupTimeline(load("memory-kumasi").events);
    expect(g.map((s) => s.title)).toEqual([undefined, "Session 1", "Session 2"]);
    expect(g[0].turns[0].title).toBe("Before the conversation");
    expect(g[2].turns.map((t) => t.title)).toEqual(["A fresh document", "Turn 2"]);
    expect(g[2].turns[1].events[0].type).toBe("user_message");
  });

  it("says how the documents of a turn grew or shrank", () => {
    const t = load("trip-compaction");
    const turn4 = groupTimeline(t.events).flatMap((s) => s.turns).find((x) => x.title === "Turn 4")!;
    const sizes = turn4.events.filter((e) => e.type === "model_call").map((e) => (e.type === "model_call" ? e.input.token_count : 0));
    expect(turn4.note).toBe(`${sizes[0]} → ${sizes[sizes.length - 1]} tokens read`);
    expect(turnOf(t.events, "c1")).toBe(4);
  });
});

describe("setup and summary", () => {
  it("describes each run from its own trace", () => {
    const c = load("trip-compaction");
    expect(setupRows(c).find((r) => r.label === "Context")!.text).toContain(String(c.harness.context!.budget));
    expect(runFacts(c).join(" · ")).toContain("(1 for compaction)");
    expect(setupRows(load("mcp-weather")).find((r) => r.label === "Tools")!.text).toContain("over MCP");
    expect(setupRows(load("memory-kumasi")).find((r) => r.label === "Memory")!.text).toMatch(/^On/);
  });

  it("gives the command that records the run", () => {
    expect(recordCommand(load("trip-compaction"))).toBe("python -m glassbox.record scenarios/trip-compaction.json");
    expect(recordCommand(load("trip-compaction--truncate"))).toBe("python -m glassbox.record scenarios/trip-compaction.json --variant truncate");
    for (const n of names) {
      const cmd = recordCommand(load(n))!;
      const file = cmd.split(" ")[3];
      expect(() => readFileSync(new URL(`pipeline/${file}`, ROOT)), n).not.toThrow();
    }
  });

  it("sums up what the app did, ending with the last answer shown", () => {
    const c = summarise(load("trip-compaction"));
    expect(c.did[0]).toMatch(/^Summarised older messages once, at turn 4: \d+ → \d+ tokens\.$/);
    const t = load("trip-compaction--truncate");
    expect(summarise(t).did[0]).toMatch(/^Dropped the oldest messages twice, at turns 4 and 5/);
    const answers = t.events.filter((e) => e.type === "assistant_message");
    expect(summarise(t).answer).toBe((answers[answers.length - 1] as { text: string }).text.trim());
    expect(summarise(load("memory-kumasi--not-asked")).did).toContain("Saved nothing to memory.");
    expect(summarise(load("memory-kumasi")).did.filter((d) => d.includes("remember"))).toEqual([]);
    expect(summarise(load("accra-umbrella")).did[0]).toMatch(/^Ran get_weather_forecast with city “Accra”, date “[\d-]+”; got condition /);
  });

  it("compares runs over the turns they share", () => {
    const base = load("accra-umbrella"), variant = load("accra-umbrella--rain-90");
    const shared = Math.min(userTurns(base), userTurns(variant));
    expect(shared).toBe(1);
    const s = summarise(base, shared);
    expect(s.question).toBe((base.events.find((e) => e.type === "user_message") as { text: string }).text);
    expect(s.answer).toBe((base.events.find((e) => e.type === "assistant_message") as { text: string }).text.trim());
    expect(s.did).toHaveLength(1);
    expect(s.moreTurns).toBe(userTurns(base) - 1);
    expect(summarise(variant, shared).moreTurns).toBe(0);
  });
});

describe("code links", () => {
  const source = (file: string) => readFileSync(new URL(`pipeline/glassbox/${file}`, ROOT), "utf8");

  it("name files and functions that exist", () => {
    for (const ref of ALL_REFS) {
      const text = source(ref.file);
      if (!ref.fn) continue;
      const [cls, fn] = ref.fn.split(".");
      const body = text.split(new RegExp(`^class ${cls}\\b`, "m"))[1];
      expect(body, `${ref.file}: class ${cls}`).toBeDefined();
      expect(body.split(/^class /m)[0], `${ref.file}: ${ref.fn}`).toMatch(new RegExp(`^    (async )?def ${fn}\\(`, "m"));
    }
  });

  it("cover every event of every run", () => {
    for (const n of names) for (const e of load(n).events) {
      const ref = producer(e);
      if (e.type === "tool_discovery" || e.type === "tool_result") { if (!e.source) continue; }
      expect(ref, `${n} ${e.id}`).toBeDefined();
      expect(ALL_REFS.some((r) => r.file === ref!.file && r.fn === ref!.fn), `${n} ${e.id}`).toBe(true);
    }
  });
});
