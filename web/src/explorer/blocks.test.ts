import { describe, expect, it } from "vitest";
import type { Token } from "../trace/schema.gen";
import { blocksOf, diffBlocks } from "./blocks";

let n = 0;
const run = (segment: Token["segment"], text: string): Token[] => text.split(" ").map((w, i) => ({ id: n++, text: (i ? " " : "") + w, segment }));
const frame = (): Token[] => [{ id: n++, text: "<|m|>", segment: "frame" }];
const doc = (...parts: [Token["segment"], string][]): Token[] => parts.flatMap(([s, t]) => [...frame(), ...run(s, t)]);

describe("blocksOf", () => {
  it("splits at markers and at a change of label, and drops the markers", () => {
    const tokens = [...frame(), ...run("system", "be brief"), ...run("memory", "lives in Kumasi"), ...frame(), ...run("user", "hi"), ...frame(), ...run("user", "again")];
    expect(blocksOf(tokens).map((b) => `${b.segment}:${b.text}:${b.tokens}`))
      .toEqual(["system:be brief:2", "memory:lives in Kumasi:3", "user:hi:1", "user:again:1"]);
  });
});

describe("diffBlocks", () => {
  const show = (a: Token[], b: Token[]) => diffBlocks(a, b).map((o) => `${o.kind}:${o.block.segment}:${o.block.text}`);
  it("shows an appended tool call and result as added messages", () => {
    const before = doc(["system", "sys"], ["user", "rain?"]);
    const after = doc(["system", "sys"], ["user", "rain?"], ["tool_call", "get weather"], ["tool_result", "5%"]);
    expect(show(before, after)).toEqual(["same:system:sys", "same:user:rain?", "add:tool_call:get weather", "add:tool_result:5%"]);
  });
  it("shows compaction as removed messages and an added summary", () => {
    const before = doc(["system", "sys"], ["user", "my sister Esi"], ["assistant", "great"], ["user", "lunch?"]);
    const after = doc(["system", "sys"], ["summary", "trip on 19 Dec"], ["user", "budget?"]);
    expect(show(before, after)).toEqual([
      "same:system:sys", "del:user:my sister Esi", "del:assistant:great", "del:user:lunch?", "add:summary:trip on 19 Dec", "add:user:budget?"]);
  });
  it("treats the same words under a different label as a different message", () => {
    expect(show(doc(["user", "note"]), doc(["summary", "note"]))).toEqual(["del:user:note", "add:summary:note"]);
  });
});
