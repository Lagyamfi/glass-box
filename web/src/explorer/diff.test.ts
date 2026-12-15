import { describe, expect, it } from "vitest";
import type { Token } from "../trace/schema.gen";
import { cleanup, countOps, diffTokens } from "./diff";

const toks = (s: string): Token[] => s.split(" ").filter(Boolean).map((text, id) => ({ id, text, segment: "frame" }));
const show = (s1: string, s2: string) =>
  diffTokens(toks(s1), toks(s2)).map((o) => `${o.kind}:${o.tokens.map((t) => t.text).join(" ")}`);

describe("diffTokens", () => {
  it("finds an appended tool result", () => {
    expect(show("sys user q gen", "sys user q call result gen")).toEqual(["same:sys user q", "add:call result", "same:gen"]);
  });
  it("finds a removed exchange and an added one (truncation)", () => {
    expect(show("sys u1 a1 u2 a2 gen", "sys u2 a2 u3 gen")).toEqual(["same:sys", "del:u1 a1", "same:u2 a2", "add:u3", "same:gen"]);
  });
  it("handles empty sides and identical documents", () => {
    expect(show("", "a b")).toEqual(["add:a b"]);
    expect(show("a b", "")).toEqual(["del:a b"]);
    expect(show("", "")).toEqual([]);
    expect(show("a b c", "a b c")).toEqual(["same:a b c"]);
  });
  it("is a shortest edit script that rebuilds both sides", () => {
    const a = "the cat sat on the mat today", b = "the dog sat on a mat";
    const ops = diffTokens(toks(a), toks(b));
    const side = (keep: string) => ops.filter((o) => o.kind !== keep).flatMap((o) => o.tokens.map((t) => t.text)).join(" ");
    expect(side("add")).toBe(a);
    expect(side("del")).toBe(b);
    expect(countOps(ops)).toEqual({ same: 4, add: 2, del: 3 });
  });
});

describe("cleanup", () => {
  const clean = (s1: string, s2: string) =>
    cleanup(diffTokens(toks(s1), toks(s2))).map((o) => `${o.kind}:${o.tokens.map((t) => t.text).join(" ")}`);
  it("folds a coincidental match inside a replaced passage", () => {
    // a summary that shares one word with the messages it replaced
    expect(clean("sys hello my sister and I travel to Kumasi gen", "sys summary: we travel by bus gen"))
      .toEqual(["same:sys", "del:hello my sister and I travel to Kumasi", "add:summary: we travel by bus", "same:gen"]);
  });
  it("folds short matches split by tiny changes (a reworded sentence)", () => {
    expect(clean("s hi I travel from Accra to Kumasi on 19 December with Esi . end x x x x x x x x x x x x gen",
                 "s summary - travel from Accra to Kumasi on Saturday , 19 December end x x x x x x x x x x x x gen"))
      .toEqual(["same:s", "del:hi I travel from Accra to Kumasi on 19 December with Esi .",
                "add:summary - travel from Accra to Kumasi on Saturday , 19 December", "same:end x x x x x x x x x x x x gen"]);
  });
  it("keeps long shared runs and leaves simple appends alone", () => {
    expect(clean("sys a b c d e f gen", "sys a b c d e f x gen")).toEqual(["same:sys a b c d e f", "add:x", "same:gen"]);
  });
  it("still rebuilds both sides", () => {
    const a = "s u1 one two three a1 u2 four gen", b = "s sum one alpha u2 four five gen";
    const ops = cleanup(diffTokens(toks(a), toks(b)));
    const side = (keep: string) => ops.filter((o) => o.kind !== keep).flatMap((o) => o.tokens.map((t) => t.text)).join(" ");
    expect(side("add")).toBe(a);
    expect(side("del")).toBe(b);
  });
});
