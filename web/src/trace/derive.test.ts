import { describe, expect, it } from "vitest";
import type { Trace } from "./schema.gen";
import {
  callsOfTurn,
  chatView,
  groupTokens,
  messagesApiRequest,
  modelCalls,
  pct,
  pick,
  segmentCounts,
  temper,
  tokensPerTurn,
} from "./derive";

const tok = (text: string, segment: any) => ({ text, segment, id: 1 });

const trace: Trace = {
  schema: "glassbox-trace/0.1",
  id: "t",
  title: "T",
  fidelity: 1,
  provenance: { kind: "recorded", source: "test", created: "2026-12-13T00:00:00Z" },
  model: { id: "m" },
  harness: {
    name: "app",
    system_prompt: "SYS",
    tools: [{ name: "get_weather_forecast", description: "d", parameters: { type: "object" } }],
  },
  events: [
    { type: "user_message", id: "u1", text: "Rain?" },
    {
      type: "model_call", id: "m1", turn: 1,
      input: { token_count: 3, tokens: [tok("SYS", "system"), tok("<t>", "tools"), tok("Rain?", "user")] },
      output: { text: "<tool_call>", stop_reason: "tool_use", steps: [] },
    },
    { type: "tool_call", id: "tc1", model_call_id: "m1", name: "get_weather_forecast", arguments: { city: "Accra" } },
    { type: "tool_result", id: "tr1", tool_call_id: "tc1", content: { rain: "5%" }, mocked: true },
    {
      type: "model_call", id: "m2", turn: 1,
      input: { token_count: 10 }, output: { text: "No.", stop_reason: "end_turn", steps: [{ token: tok("No", "assistant") }] },
    },
    { type: "assistant_message", id: "a1", model_call_id: "m2", text: "No." },
    { type: "user_message", id: "u2", text: "Kumasi?" },
    {
      type: "model_call", id: "m3", turn: 2,
      input: { token_count: 20 }, output: { text: "Maybe.", stop_reason: "end_turn", steps: [{ token: tok("May", "assistant") }, { token: tok("be", "assistant") }] },
    },
    { type: "assistant_message", id: "a2", model_call_id: "m3", text: "Maybe." },
  ],
};

describe("derive", () => {
  it("finds calls by role in a turn", () => {
    const t1 = callsOfTurn(trace, 1);
    expect(t1.toolRequest?.id).toBe("m1");
    expect(t1.answer?.id).toBe("m2");
    expect(modelCalls(trace)).toHaveLength(3);
  });

  it("counts tokens by segment", () => {
    const c = segmentCounts(modelCalls(trace)[0]);
    expect(c.system).toBe(1);
    expect(c.user).toBe(1);
    expect(c.frame).toBe(0);
  });

  it("merges consecutive tokens of a segment", () => {
    const g = groupTokens([tok("a", "user"), tok("b", "user"), tok("c", "frame")]);
    expect(g).toEqual([{ segment: "user", text: "ab" }, { segment: "frame", text: "c" }]);
  });

  it("builds the chat view with tool notes", () => {
    expect(chatView(trace, 1)).toEqual([
      { kind: "user", text: "Rain?" },
      { kind: "note", text: "Checked the weather forecast" },
      { kind: "assistant", text: "No." },
    ]);
    expect(chatView(trace)).toHaveLength(5);
  });

  it("re-expresses a call as a Messages API request", () => {
    const req = messagesApiRequest(trace, modelCalls(trace)[1]);
    expect(req.system).toBe("SYS");
    expect(req.tools[0].input_schema).toEqual({ type: "object" });
    expect(req.messages).toEqual([
      { role: "user", content: "Rain?" },
      { role: "assistant", content: [{ type: "tool_use", id: "toolu_01", name: "get_weather_forecast", input: { city: "Accra" } }] },
      { role: "user", content: [{ type: "tool_result", tool_use_id: "toolu_01", content: '{"rain":"5%"}' }] },
    ]);
  });

  it("temperature sharpens and flattens but keeps a distribution", () => {
    const alts = [{ text: "a", logprob: Math.log(0.6) }, { text: "b", logprob: Math.log(0.3) }];
    const exact = temper(alts, 1), cold = temper(alts, 0.2), hot = temper(alts, 2);
    expect(exact[0].p).toBeCloseTo(0.6);
    expect(exact[2]).toMatchObject({ other: true });
    expect(exact[2].p).toBeCloseTo(0.1);
    expect(cold[0].p).toBeGreaterThan(0.95);
    expect(hot[0].p).toBeLessThan(0.6);
    expect(cold.reduce((a, c) => a + c.p, 0)).toBeCloseTo(1);
  });

  it("picks by cumulative probability", () => {
    expect(pick([0.5, 0.5], 0.2)).toBe(0);
    expect(pick([0.5, 0.5], 0.7)).toBe(1);
    expect(pick([0.5, 0.5], 0.9999)).toBe(1);
  });

  it("estimates growth per turn from the last two answers", () => {
    expect(tokensPerTurn(trace)).toBe(20 + 2 - (10 + 1));
  });

  it("formats percentages for lay readers", () => {
    expect(pct(0.6748)).toBe("67%");
    expect(pct(0.0412)).toBe("4.1%");
    expect(pct(0.0001)).toBe("<0.1%");
    expect(pct(0.999)).toBe("99%+");
  });
});
