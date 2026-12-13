import { describe, expect, it } from "vitest";
import { BackendError, createBackend, parseBackendSpec, parseGradioEvents, spaceHost } from "./backend";

describe("backend selection", () => {
  it("defaults to recorded files", () => {
    expect(parseBackendSpec(undefined)).toEqual({ kind: "static" });
    expect(parseBackendSpec("static")).toEqual({ kind: "static" });
    expect(createBackend({ kind: "static" }).live).toBe(false);
  });

  it("parses Space and HTTP backends", () => {
    expect(parseBackendSpec("space:Ghana-NLP/glass-box")).toEqual({ kind: "space", space: "Ghana-NLP/glass-box" });
    expect(parseBackendSpec("http:https://gpu.example.org/")).toEqual({ kind: "http", url: "https://gpu.example.org" });
    expect(createBackend({ kind: "http", url: "https://gpu.example.org" }).label).toBe("gpu.example.org");
  });

  it("rejects malformed specs", () => {
    expect(() => parseBackendSpec("space:nope")).toThrow(BackendError);
    expect(() => parseBackendSpec("http:ftp://x")).toThrow(BackendError);
    expect(() => parseBackendSpec("cluster")).toThrow(BackendError);
  });

  it("knows the Space's public host", () => {
    expect(spaceHost("Ghana-NLP/glass-box")).toBe("https://ghana-nlp-glass-box.hf.space");
  });
});

describe("gradio event stream", () => {
  it("returns the completed payload", () => {
    expect(parseGradioEvents('event: generating\ndata: null\n\nevent: complete\ndata: ["{\\"a\\":1}"]\n')).toEqual(['{"a":1}']);
  });
  it("surfaces engine errors", () => {
    expect(() => parseGradioEvents("event: error\ndata: \"too long\"\n")).toThrow('"too long"');
    expect(() => parseGradioEvents("event: heartbeat\ndata: null\n")).toThrow(BackendError);
  });
});
