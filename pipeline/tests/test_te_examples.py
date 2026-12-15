"""The forward-pass page's stored examples: structure, and agreement with the page's own settings.

Comparing them with the model itself needs the 1.2 GB export:
    python -m glassbox.te_examples <model_dir> ../forward-pass/src/constants/examples --check
"""
import pathlib
import re

from glassbox import te_examples

ROOT = pathlib.Path(__file__).resolve().parents[2] / "forward-pass"
STORED = te_examples.read(ROOT / "src" / "constants" / "examples")


def test_examples_match_the_page_list():
    store = (ROOT / "src" / "store" / "index.ts").read_text()
    block = store[store.index("inputTextExample"):]
    block = block[:block.index("];")]
    assert re.findall(r"'([^']*)'|\"([^\"]*)\"", block) and \
        [a or b for a, b in re.findall(r"'([^']*)'|\"([^\"]*)\"", block)] == te_examples.EXAMPLES
    assert [e["prompt"] for e in STORED] == te_examples.EXAMPLES


def test_examples_have_the_model_shape():
    for e in STORED:
        s = len(e["tokens"])
        assert len(e["tokenIds"]) == s
        assert (e["layers"], e["heads"], e["vocab"]) == (40, 16, 100352)
        assert len(e["raw"]) == 40 and all(len(heads) == 16 for heads in e["raw"])
        assert all(len(m) == s * s for heads in e["raw"] for m in heads)
        assert e["scaling"] == 1 / 128


def test_top_logits_are_sorted_and_labelled():
    for e in STORED:
        scores = [v for _, v in e["top"]]
        assert scores == sorted(scores, reverse=True)
        assert len(e["topTokens"]) == te_examples.TOP_SHOWN


def test_differences_spots_a_change():
    a = STORED[2]
    b = {**a, "raw": [[[v + 0.5 for v in m] for m in heads] for heads in a["raw"]]}
    assert te_examples.differences([a], [a]) == []
    assert any("attention scores differ" in p for p in te_examples.differences([a], [b]))
