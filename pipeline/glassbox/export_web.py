"""Export a model for the browser with its internals as extra outputs (fidelity 2, no server).

    python -m glassbox.export_web ibm-granite/granite-4.0-1b --out ../web-models/granite-4.0-1b-glassbox

Standard browser builds only return logits. This graph runs the model on a prompt (no KV cache; the
browser re-runs it per token, fine for short live examples) and returns, for the last position:

  final_logprobs / final_ids   top-K next-token candidates (log-probabilities)
  lens_logprobs / lens_ids     top-k guesses read out after every layer (logit lens), [L+1, k]
  attention                    where the last token attends, per layer and head, [L, heads, seq]

The outputs map directly onto glassbox-internals/0.1 (StepInternals), so the website draws live
results with the same components as recorded ones. Weights are quantised to 4 bits for download size.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time

TOP_K = 20
LENS_K = 5


def build_wrapper(model):
    import torch

    base = model.model
    scale = float(getattr(model.config, "logits_scaling", 1.0) or 1.0)

    class GlassBoxGraph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids):
            out = base(input_ids=input_ids, output_hidden_states=True, output_attentions=True, use_cache=False)
            hs = out.hidden_states
            last = torch.stack([h[0, -1] for h in hs])  # [L+1, d]
            # The final hidden state already has the model's last norm applied; earlier ones need it.
            normed = torch.cat([base.norm(last[:-1]), last[-1:]], dim=0)
            logp = torch.log_softmax(model.lm_head(normed).float() / scale, dim=-1)  # [L+1, V]
            final_lp, final_ids = torch.topk(logp[-1], TOP_K)
            lens_lp, lens_ids = torch.topk(logp, LENS_K, dim=-1)
            attention = torch.stack([a[0, :, -1, :] for a in out.attentions]).float()  # [L, H, seq]
            return final_lp, final_ids, lens_lp, lens_ids, attention

    return GlassBoxGraph().eval()


def check_against_model(model, wrapper, tok, prompt: str) -> dict:
    """The wrapper's final layer must reproduce the model's own next-token distribution."""
    import torch

    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        ref = torch.log_softmax(model(ids).logits[0, -1].float(), -1)
        final_lp, final_ids, lens_lp, lens_ids, attn = wrapper(ids)
    ref_top = torch.topk(ref, TOP_K)
    assert torch.equal(ref_top.indices, final_ids), "wrapper top tokens differ from the model"
    assert torch.allclose(ref_top.values, final_lp, atol=1e-3), "wrapper probabilities differ from the model"
    assert torch.equal(lens_ids[-1], final_ids[:LENS_K]), "final lens layer must equal the output"
    return {"prompt": prompt, "ids": ids[0].tolist(), "top": [[tok.decode([int(i)]), round(float(v), 5)]
                                                               for v, i in zip(final_lp[:5], final_ids[:5])],
            "attention_shape": list(attn.shape)}


def int8_embeddings(model, min_elements: int = 1_000_000) -> None:
    """Replace Gather(W) on large float tables with per-row int8: Gather(Wq) -> Cast -> * Gather(scale)."""
    import numpy as np
    from onnx import helper, numpy_helper, TensorProto

    inits = {t.name: t for t in model.graph.initializer}
    new_nodes = []
    for node in model.graph.node:
        w = inits.get(node.input[0]) if node.op_type == "Gather" else None
        if w is None or w.data_type != TensorProto.FLOAT or np.prod(w.dims) < min_elements:
            new_nodes.append(node)
            continue
        arr = numpy_helper.to_array(w)
        scale = np.maximum(np.abs(arr).max(axis=1, keepdims=True), 1e-8) / 127.0
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        base = w.name
        model.graph.initializer.remove(w)
        model.graph.initializer.extend([numpy_helper.from_array(q, base + "_int8"),
                                        numpy_helper.from_array(scale.astype(np.float32), base + "_scale")])
        ids, out = node.input[1], node.output[0]
        new_nodes += [
            helper.make_node("Gather", [base + "_int8", ids], [out + "_q"], axis=0, name=node.name + "_q"),
            helper.make_node("Gather", [base + "_scale", ids], [out + "_s"], axis=0, name=node.name + "_s"),
            helper.make_node("Cast", [out + "_q"], [out + "_f"], to=TensorProto.FLOAT, name=node.name + "_cast"),
            helper.make_node("Mul", [out + "_f", out + "_s"], [out], name=node.name + "_mul"),
        ]
        print(f"int8 lookup table: {base} {list(w.dims)}", file=sys.stderr)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)


def quantize(fp32: pathlib.Path, out_name: str = "glassbox_q4.onnx") -> pathlib.Path:
    """4-bit weights for every MatMul (block size 32), written next to the fp32 graph as one data file."""
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    src = onnx.load(str(fp32))
    if not src.graph.node:  # e.g. the export was cut short by a full disk
        raise SystemExit(f"{fp32} has no graph nodes; re-run the export")
    q = MatMulNBitsQuantizer(src, block_size=32, is_symmetric=True, op_types_to_quantize=("MatMul",))
    q.process()
    # The vocabulary table (100k x 2048) would stay at 32 bits (~820 MB). The 4-bit lookup op
    # (GatherBlockQuantized) is missing from the browser's WASM runtime, so use 8 bits with standard ops.
    int8_embeddings(q.model.model)
    out = fp32.with_name(out_name)  # the graph records its weights file as <out_name>.data
    q.model.save_model_to_file(str(out), use_external_data_format=True)
    size = out.stat().st_size + sum(p.stat().st_size for p in out.parent.glob(out.name + ".data"))
    if size < 10_000_000:
        raise SystemExit(f"{out} is only {size} bytes; something went wrong")
    print(f"quantised to 4 bits: {out} ({size / 1e9:.2f} GB)", file=sys.stderr)
    return out


def main(argv: list[str] | None = None) -> None:
    if argv is None and len(sys.argv) > 2 and sys.argv[1] == "--quantize-only":
        quantize(pathlib.Path(sys.argv[2]))
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--no-quantize", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    onnx_dir = a.out / "onnx"
    onnx_dir.mkdir(exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").eval()
    wrapper = build_wrapper(model)
    check = check_against_model(model, wrapper, tok, "The capital of Ghana is")
    print("wrapper matches the model:", check, file=sys.stderr)

    # The browser always sends one unpacked sequence. transformers' packed-sequence detection uses torch.diff,
    # which has no ONNX equivalent, so switch it off for export (it would always answer "not packed" anyway).
    import transformers.masking_utils as mu
    mu.find_packed_sequence_indices = lambda position_ids: None

    fp32 = onnx_dir / "glassbox_fp32.onnx"
    t0 = time.time()
    example = tok("The capital of Ghana is", return_tensors="pt").input_ids
    torch.onnx.export(
        wrapper, (example,), str(fp32), dynamo=False, opset_version=20,  # 20+: ops in the form the 4-bit quantiser (opset 21) expects
        input_names=["input_ids"],
        output_names=["final_logprobs", "final_ids", "lens_logprobs", "lens_ids", "attention"],
        dynamic_axes={"input_ids": {1: "seq"}, "attention": {2: "seq"}},
        do_constant_folding=True,
    )
    print(f"exported in {time.time() - t0:.0f}s", file=sys.stderr)

    final = fp32 if a.no_quantize else onnx_dir / "glassbox_q4.onnx"

    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json", "generation_config.json"]:
        src = pathlib.Path(tok.name_or_path) / f
        if src.exists():
            shutil.copy(src, a.out / f)
    tok.save_pretrained(a.out)
    model.config.save_pretrained(a.out)
    meta = {
        "format": "glassbox-web-model/0.1", "source_model": a.model, "graph": final.name,
        "data": final.name + ".data",
        "layers": model.config.num_hidden_layers, "heads": model.config.num_attention_heads,
        "top_k": TOP_K, "lens_k": LENS_K, "quantized": not a.no_quantize, "check": check,
        "outputs": {"final_logprobs": "[K]", "final_ids": "[K]", "lens_logprobs": "[L+1, k]", "lens_ids": "[L+1, k]",
                    "attention": "[L, heads, seq]"},
    }
    (a.out / "glassbox.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {a.out}", file=sys.stderr)
    if not a.no_quantize:
        # Quantise in a fresh process image: this one still holds the PyTorch model (~7 GB) even after `del`,
        # and the quantiser needs about as much again. exec replaces this process, freeing everything.
        import os

        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable, "-m", "glassbox.export_web", "--quantize-only", str(fp32)])


if __name__ == "__main__":
    main()
