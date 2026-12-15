"""Export a model for the forward-pass view (the Transformer Explainer fork in forward-pass/).

    python -m glassbox.export_te ibm-granite/granite-4.0-1b --out /path/granite-4.0-1b-forward-pass

Transformer Explainer draws every attention head's matrices. This graph runs the real Hugging Face model
and, through hooks on each attention layer, recomputes the per-head scores from that layer's own query/key
projections and rotary position encoding:

  final_logits  [vocab]          next-token scores for the last position (the model's own logits)
  attn_raw      [L, H, S, S]     query . key
  attn_scaled   [L, H, S, S]     x the layer's scaling (Granite: attention_multiplier = 1/128)
  attn_masked   [L, H, S, S]     future positions set to -inf (causal mask)
  attn_softmax  [L, H, S, S]     attention weights (what the model uses; no dropout at inference)

The forward path itself is untouched; the recomputed softmax is checked against the attention weights the
model reports, and the logits against the model's own output. Weights are then compressed like export_web.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time


def build_wrapper(model):
    import torch
    from transformers.models.granitemoehybrid import modeling_granitemoehybrid as gm

    layers = model.model.layers

    class ForwardPassGraph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self._captured: list[tuple] = []
            for layer in layers:
                layer.self_attn.register_forward_hook(self._hook, with_kwargs=True)

        def _hook(self, module, args, kwargs, output):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            b, s, _ = hs.shape
            hd = module.head_dim
            q = module.q_proj(hs).view(b, s, -1, hd).transpose(1, 2)
            k = module.k_proj(hs).view(b, s, -1, hd).transpose(1, 2)
            q, k = gm.apply_rotary_pos_emb(q, k, cos, sin)
            k = gm.repeat_kv(k, module.num_key_value_groups)  # grouped-query attention: share K across heads
            raw = torch.matmul(q, k.transpose(2, 3))[0]  # [H, S, S]
            scaled = raw * module.scaling
            future = torch.triu(torch.ones(s, s, dtype=torch.bool, device=raw.device), diagonal=1)
            masked = scaled.masked_fill(future, float("-inf"))
            soft = torch.softmax(masked.float(), dim=-1)
            self._captured.append((raw, scaled, masked, soft))

        def forward(self, input_ids):
            self._captured = []
            out = self.model(input_ids=input_ids, use_cache=False)
            raw, scaled, masked, soft = (torch.stack([c[i] for c in self._captured]) for i in range(4))
            return out.logits[0, -1].float(), raw.float(), scaled.float(), masked.float(), soft

    return ForwardPassGraph().eval()


def check(model, wrapper, tok, prompt: str) -> dict:
    """Recomputed attention must equal the model's own attention weights; logits must be the model's."""
    import torch

    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        ref = model(ids, output_attentions=True, use_cache=False)
        logits, raw, scaled, masked, soft = wrapper(ids)
    ref_att = torch.stack([a[0] for a in ref.attentions]).float()
    err = float((ref_att - soft).abs().max())
    assert err < 1e-4, f"recomputed attention differs from the model's by {err}"
    assert torch.allclose(logits, ref.logits[0, -1].float(), atol=1e-4), "logits differ from the model's"
    top = torch.topk(torch.softmax(logits, -1), 3)
    return {"prompt": prompt, "attention_max_abs_error": err, "shape": list(soft.shape),
            "top": [[tok.decode([int(i)]), round(float(v), 4)] for v, i in zip(top.values, top.indices)]}


def main(argv: list[str] | None = None) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    onnx_dir = a.out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").eval()
    wrapper = build_wrapper(model)
    result = check(model, wrapper, tok, "Data visualization empowers users to")
    print("checked against the model:", result, file=sys.stderr)

    import transformers.masking_utils as mu  # no ONNX op for torch.diff; one unpacked sequence anyway
    mu.find_packed_sequence_indices = lambda position_ids: None

    fp32 = onnx_dir / "forward_pass_fp32.onnx"
    t0 = time.time()
    example = tok("Data visualization empowers users to", return_tensors="pt").input_ids
    torch.onnx.export(
        wrapper, (example,), str(fp32), dynamo=False, opset_version=20,
        input_names=["input"],
        output_names=["final_logits", "attn_raw", "attn_scaled", "attn_masked", "attn_softmax"],
        dynamic_axes={"input": {1: "seq"}, **{n: {2: "seq", 3: "seq2"} for n in
                                              ["attn_raw", "attn_scaled", "attn_masked", "attn_softmax"]}},
        do_constant_folding=True,
    )
    print(f"exported in {time.time() - t0:.0f}s", file=sys.stderr)

    write_meta(a.model, a.out, result)

    # Compress in a fresh process (this one holds ~7 GB of PyTorch weights), with export_web's settings.
    import os

    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, "-c",
                              "import pathlib,sys; from glassbox.export_web import quantize;"
                              f"quantize(pathlib.Path({str(fp32)!r}), 'forward_pass_q4.onnx')"])


def legacy_tokenizer(out: pathlib.Path) -> None:
    """Rewrite the saved tokenizer in the older layout transformers.js 2.x reads.

    The explainer page uses @xenova/transformers 2.17, which expects BPE merges as "a b" strings and a
    tokenizer class it knows. Byte-level BPE vocabularies have no literal spaces, so the two layouts
    hold the same merges.
    """
    path = out / "tokenizer.json"
    t = json.loads(path.read_text())
    merges = t["model"]["merges"]
    if merges and isinstance(merges[0], list):
        if any(" " in part for pair in merges for part in pair):
            raise SystemExit("tokenizer has merges containing spaces; the legacy layout cannot hold them")
        t["model"]["merges"] = [" ".join(pair) for pair in merges]
        path.write_text(json.dumps(t, ensure_ascii=False))
    cfg_path = out / "tokenizer_config.json"
    tc = json.loads(cfg_path.read_text())
    if tc.get("tokenizer_class") == "TokenizersBackend":
        tc["tokenizer_class"] = "GPT2Tokenizer"
        cfg_path.write_text(json.dumps(tc, ensure_ascii=False, indent=2))


def write_meta(model_id: str, out: pathlib.Path, check_result: dict | None = None) -> None:
    """Tokenizer, config and glassbox-forward-pass.json (no weights needed)."""
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    tok.save_pretrained(out)
    legacy_tokenizer(out)
    cfg.save_pretrained(out)
    meta = {
        "format": "glassbox-forward-pass/0.1", "source_model": model_id,
        "graph": "forward_pass_q4.onnx", "data": "forward_pass_q4.onnx.data",
        "layer_num": cfg.num_hidden_layers, "attention_head_num": cfg.num_attention_heads,
        "kv_head_num": cfg.num_key_value_heads, "dimension": cfg.hidden_size,
        "head_dim": cfg.hidden_size // cfg.num_attention_heads, "mlp_dimension": cfg.intermediate_size,
        "vocab_size": cfg.vocab_size, "attention_scaling": cfg.attention_multiplier,
        "embedding_multiplier": cfg.embedding_multiplier, "residual_multiplier": cfg.residual_multiplier,
        "logits_scaling": cfg.logits_scaling, "check": check_result,
    }
    (out / "glassbox-forward-pass.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
