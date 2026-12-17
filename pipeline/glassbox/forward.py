"""The forward pass outside the browser.

The forward-pass page (forward-pass/) runs one ONNX graph in the visitor's browser: token ids in, the
next-token logits and every layer's attention out (see export_te.py, which writes the graph). This module
runs the same graph and the same weights with onnxruntime on this machine instead. What changes is where the
numbers are computed and how long that takes (and their last digits: the two runtimes round differently).

    fp = ForwardPass.from_dir(fetch())      # downloads the graph and weights once (about 1.2 GB)
    result = fp.run([1, 2, 3])              # token ids, as the page's tokenizer produced them
    blob = pack(result)                     # what GET/POST /v1/forward sends back (see pack)

The tokenizer stays in the page: this side only ever sees token ids, never text.
"""
from __future__ import annotations

import json
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .engine import EngineError

FORMAT = "glassbox-forward/0.1"
REPO = "Ghana-NLP/granite-4.0-1b-forward-pass"
META_FILE = "glassbox-forward-pass.json"
# Four attention tensors of [layers, heads, S, S] float32 go back with every pass: 32 tokens is about
# 10 MB for Granite's 40 layers of 16 heads. The page itself stops at a dozen words.
MAX_TOKENS = 32
OUTPUTS = ("final_logits", "attn_raw", "attn_scaled", "attn_masked", "attn_softmax")


@dataclass
class ForwardResult:
    tensors: dict  # name -> numpy float32 array, in OUTPUTS order
    ms: float      # time inside onnxruntime for this pass


class ForwardPass:
    def __init__(self, graph: str | Path, meta: dict | None = None, threads: int | None = None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
        self.threads = options.intra_op_num_threads or _cpu_count()
        self.meta = meta or {}
        shapes = {o.name: o.shape for o in self.session.get_outputs()}
        missing = [n for n in OUTPUTS if n not in shapes]
        if missing:
            raise ValueError(f"{graph} is not a forward-pass graph: no output {', '.join(missing)}")
        self.vocab = int(shapes["final_logits"][0])
        self._lock = threading.Lock()  # one pass at a time: passes share the same cores

    @classmethod
    def from_dir(cls, model_dir: str | Path, threads: int | None = None) -> "ForwardPass":
        """A folder laid out like the model repository: glassbox-forward-pass.json and onnx/."""
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / META_FILE).read_text())
        return cls(model_dir / "onnx" / meta["graph"], meta, threads)

    def info(self) -> dict:
        return {
            "format": FORMAT,
            "model": self.meta.get("source_model", "unknown"),
            "layers": self.meta.get("layer_num"),
            "heads": self.meta.get("attention_head_num"),
            "vocab": self.vocab,
            "max_tokens": MAX_TOKENS,
            "runtime": "onnxruntime",
            "provider": self.session.get_providers()[0],
            "threads": self.threads,
        }

    def run(self, ids: list[int]) -> ForwardResult:
        import numpy as np

        if not isinstance(ids, list) or not ids or not all(type(i) is int for i in ids):
            raise EngineError("ids must be a non-empty list of token ids")
        if len(ids) > MAX_TOKENS:
            raise EngineError(f"at most {MAX_TOKENS} tokens in one pass")
        if min(ids) < 0 or max(ids) >= self.vocab:
            raise EngineError(f"token ids must be between 0 and {self.vocab - 1}")
        feed = {"input": np.asarray([ids], dtype=np.int64)}
        with self._lock:
            started = time.perf_counter()
            outputs = self.session.run(list(OUTPUTS), feed)
            ms = (time.perf_counter() - started) * 1000
        return ForwardResult({n: np.ascontiguousarray(a, dtype="<f4") for n, a in zip(OUTPUTS, outputs)}, ms)


def pack(result: ForwardResult) -> bytes:
    """One pass as bytes: a JSON header, then every tensor's float32 values (little-endian).

        bytes 0..3    N, the header's length (unsigned 32-bit, little-endian); N is a multiple of 4
        bytes 4..4+N  the header as UTF-8 JSON, padded with spaces:
                      {"format", "ms", "tensors": [{"name", "dims", "offset", "length"}, ...]}
        the rest      the tensors' values; "offset" and "length" count float32 values from here

    Binary rather than JSON because the masked attention holds -inf, which JSON cannot carry, and
    because a pass is a megabyte or more of numbers.
    """
    tensors, at = [], 0
    for name, array in result.tensors.items():
        tensors.append({"name": name, "dims": list(array.shape), "offset": at, "length": int(array.size)})
        at += int(array.size)
    header = json.dumps({"format": FORMAT, "ms": round(result.ms, 2), "tensors": tensors}).encode()
    header += b" " * (-len(header) % 4)
    return struct.pack("<I", len(header)) + header + b"".join(a.tobytes() for a in result.tensors.values())


def unpack(blob: bytes) -> tuple[dict, dict]:
    """The inverse of pack: (header, {name: array}). The page does the same in forward-pass/src/glassbox/engine.ts."""
    import numpy as np

    (n,) = struct.unpack_from("<I", blob, 0)
    header = json.loads(blob[4:4 + n])
    values = np.frombuffer(blob, dtype="<f4", offset=4 + n)
    return header, {
        t["name"]: values[t["offset"]:t["offset"] + t["length"]].reshape(t["dims"]) for t in header["tensors"]
    }


def fetch(repo: str = REPO) -> Path:
    """Download the graph, its weights and its description from Hugging Face (kept in the usual cache)."""
    from huggingface_hub import hf_hub_download

    meta_path = Path(hf_hub_download(repo, META_FILE))
    meta = json.loads(meta_path.read_text())
    for name in (meta["graph"], meta["data"]):
        hf_hub_download(repo, f"onnx/{name}")
    return meta_path.parent


def _cpu_count() -> int:
    import os

    return os.cpu_count() or 1
