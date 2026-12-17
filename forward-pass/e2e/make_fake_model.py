"""Writes e2e/fixtures/fake_forward_pass.onnx: a stand-in for the forward-pass model, a few kilobytes.

    python e2e/make_fake_model.py        (needs only the `onnx` package)

The real graph (pipeline/glassbox/export_te.py) is 1.2 GB, too large for a test run. This one has the same
input and outputs, so the page's own code runs unchanged, and its answers are easy to predict:

  final_logits  [vocab]        the token whose id is (last input id + 1) gets all the probability
  attn_raw, attn_scaled        [40, 16, S, S] zeros
  attn_masked                  zeros with -inf above the diagonal (the causal mask)
  attn_softmax                 each token attends equally to itself and every earlier token
"""
import pathlib

import onnx
from onnx import TensorProto as T
from onnx import helper as h

LAYERS, HEADS, VOCAB = 40, 16, 100352


def const(name: str, values, dtype=T.INT64):
    values = values if isinstance(values, list) else [values]
    return h.make_tensor(name, dtype, [len(values)], values)


nodes = [
    h.make_node("Shape", ["input"], ["shape"]),
    h.make_node("Gather", ["shape", "one"], ["seq"]),                      # [S]
    h.make_node("Squeeze", ["input", "zero"], ["ids"]),                    # [S]
    h.make_node("Gather", ["ids", "minus_one"], ["last"]),                 # [1]
    h.make_node("Add", ["last", "one"], ["next"]),
    h.make_node("Mod", ["next", "vocab"], ["next_id"]),
    h.make_node("OneHot", ["next_id", "vocab", "off_on"], ["hot"], axis=-1),  # [1, vocab]
    h.make_node("Squeeze", ["hot", "zero"], ["final_logits"]),
    h.make_node("Concat", ["layers_heads", "seq", "seq"], ["attn_shape"], axis=0),
    h.make_node("ConstantOfShape", ["attn_shape"], ["attn_raw"], value=h.make_tensor("z", T.FLOAT, [1], [0.0])),
    h.make_node("Identity", ["attn_raw"], ["attn_scaled"]),
    h.make_node("ConstantOfShape", ["attn_shape"], ["neg_inf"],
                value=h.make_tensor("n", T.FLOAT, [1], [float("-inf")])),
    h.make_node("Trilu", ["neg_inf", "one_scalar"], ["attn_masked"], upper=1),   # -inf strictly above the diagonal
    h.make_node("Softmax", ["attn_masked"], ["attn_softmax"], axis=-1),
]
graph = h.make_graph(
    nodes, "fake_forward_pass",
    [h.make_tensor_value_info("input", T.INT64, [1, "seq"])],
    [h.make_tensor_value_info("final_logits", T.FLOAT, [VOCAB])]
    + [h.make_tensor_value_info(n, T.FLOAT, [LAYERS, HEADS, "seq", "seq2"])
       for n in ("attn_raw", "attn_scaled", "attn_masked", "attn_softmax")],
    initializer=[
        const("zero", 0), const("one", 1), const("minus_one", -1), const("vocab", VOCAB),
        const("layers_heads", [LAYERS, HEADS]), const("off_on", [0.0, 20.0], T.FLOAT),
        h.make_tensor("one_scalar", T.INT64, [], [1]),
    ],
)
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
onnx.checker.check_model(model)
out = pathlib.Path(__file__).parent / "fixtures" / "fake_forward_pass.onnx"
out.parent.mkdir(exist_ok=True)
onnx.save(model, out)
print(f"wrote {out} ({out.stat().st_size} bytes)")
