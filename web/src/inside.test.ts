import { describe, expect, it } from "vitest";
import { guessPath, settleLayer } from "./inside";

const L = (...tops: [string, number][]) => tops.map((t) => [t, ["x", -9] as [string, number]]);

describe("layer tower helpers", () => {
  it("finds the layer from which the guess stays the final one", () => {
    const lens = L(["a", -5], ["Yes", -1], ["According", -0.9], ["Yes", -0.8], ["According", -0.5], ["According", -0.1]);
    expect(settleLayer(lens)).toBe(4);
  });

  it("settles at 0 when every layer agrees", () => {
    expect(settleLayer(L(["a", -1], ["a", -1]))).toBe(0);
  });

  it("traces readable guesses without repeats, skipping noise", () => {
    const lens = L(["junk", -6], ["There", -2], ["There", -1.5], ["Yes", -1], ["According", -0.2]);
    expect(guessPath(lens)).toEqual(["There", "Yes", "According"]);
  });
});
