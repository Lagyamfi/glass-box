import { describe, expect, it } from "vitest";
import { toLiveResult } from "./format";

describe("web model outputs", () => {
  it("reshape into the scenes' lens and attention shapes", () => {
    const decode = (i: number) => `t${i}`;
    const r = toLiveResult({
      final_logprobs: [-0.1, -2.5], final_ids: [7, 9],
      lens_logprobs: [-5, -6, -1, -3, -0.1, -2.5], lens_ids: [1, 2, 3, 4, 7, 9], // 3 layers (L+1), k=2
      attention: [0.5, 0.5, 0, 1, /* layer 2 */ 1, 0, 1, 0], attention_dims: [2, 2, 2], // L=2, heads=2, seq=2
    }, [5, 6], decode, { lens_k: 2 });
    expect(r.tokens).toEqual([{ id: 5, text: "t5" }, { id: 6, text: "t6" }]);
    expect(r.final[0]).toEqual(["t7", -0.1]);
    expect(r.lens).toHaveLength(3);
    expect(r.lens[2][0]).toEqual(["t7", -0.1]);
    expect(r.attention).toEqual([[0.25, 0.75], [1, 0]]);
  });
});
