"""The forward pass served from this machine: the runner, the bytes it sends, and who may ask for them.

Uses the stand-in graph the browser tests use (forward-pass/e2e/make_fake_model.py): same input and outputs as
the real one, and it predicts the token whose id is one more than the last one given.
"""
import pathlib

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("onnxruntime")
from fastapi.testclient import TestClient  # noqa: E402

from glassbox.engine import EngineError  # noqa: E402
from glassbox.forward import FORMAT, MAX_TOKENS, OUTPUTS, ForwardPass, pack, unpack  # noqa: E402
from glassbox.serve.http import create_app  # noqa: E402
from glassbox.serve.local import PAGE, SITE, build, link  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
GRAPH = ROOT / "forward-pass" / "e2e" / "fixtures" / "fake_forward_pass.onnx"
META = {"source_model": "stand-in", "layer_num": 40, "attention_head_num": 16}


@pytest.fixture(scope="module")
def fp():
    return ForwardPass(GRAPH, META, threads=1)


def test_a_pass_returns_logits_and_every_layers_attention(fp):
    result = fp.run([5, 6, 7])
    assert list(result.tensors) == list(OUTPUTS)
    assert result.tensors["final_logits"].shape == (fp.vocab,)
    assert int(result.tensors["final_logits"].argmax()) == 8
    for name in OUTPUTS[1:]:
        assert result.tensors[name].shape == (40, 16, 3, 3)
    assert result.ms > 0


def test_packed_bytes_unpack_to_the_same_numbers(fp):
    result = fp.run([1, 2, 3, 4])
    blob = pack(result)
    header, tensors = unpack(blob)
    assert header["format"] == FORMAT and (int.from_bytes(blob[:4], "little")) % 4 == 0
    assert [t["name"] for t in header["tensors"]] == list(OUTPUTS)
    for name, array in result.tensors.items():
        assert np.array_equal(tensors[name], array)
    # the causal mask survives the trip: -inf above the diagonal, which JSON could not carry
    masked = tensors["attn_masked"][0, 0]
    assert np.isneginf(masked[0, 1]) and masked[1, 0] == 0
    assert tensors["attn_softmax"][0, 0, 1].tolist() == [0.5, 0.5, 0.0, 0.0]


def test_requests_outside_the_limits_are_refused(fp):
    for bad in ([], [1.5], ["1"], [True], [-1], [fp.vocab], [0] * (MAX_TOKENS + 1), "123", None):
        with pytest.raises(EngineError):
            fp.run(bad)
    fp.run([0] * MAX_TOKENS)


def test_info_says_what_runs_it(fp):
    info = fp.info()
    assert info["format"] == FORMAT and info["layers"] == 40 and info["heads"] == 16
    assert info["vocab"] == 100352 and info["threads"] == 1 and info["max_tokens"] == MAX_TOKENS


def test_http_routes(fp):
    client = TestClient(build(fp, [SITE]), base_url="http://127.0.0.1:8765")
    assert client.get("/v1/forward").json()["model"] == "stand-in"
    r = client.post("/v1/forward", json={"ids": [10, 11]})
    assert r.status_code == 200 and r.headers["content-type"] == "application/octet-stream"
    header, tensors = unpack(r.content)
    assert int(tensors["final_logits"].argmax()) == 12 and header["ms"] > 0
    assert client.post("/v1/forward", json={"ids": []}).status_code == 422
    assert client.post("/v1/forward", json={"ids": [0] * (MAX_TOKENS + 1)}).status_code == 422


def test_only_the_site_and_this_machine_may_ask(fp):
    client = TestClient(build(fp, [SITE]), base_url="http://127.0.0.1:8765")
    ok = {"ids": [1]}
    assert client.post("/v1/forward", json=ok).status_code == 200                                  # no page at all (curl)
    for origin in (SITE, "http://localhost:5173", "http://127.0.0.1:4174"):
        r = client.post("/v1/forward", json=ok, headers={"Origin": origin})
        assert r.status_code == 200 and r.headers["access-control-allow-origin"] == origin
    for origin in ("https://example.com", "http://localhost.example.com", "https://lagyamfi.github.io.example.com", "null"):
        assert client.post("/v1/forward", json=ok, headers={"Origin": origin}).status_code == 403
    # a page that points its own name at 127.0.0.1 arrives with that name as Host
    assert client.post("/v1/forward", json=ok, headers={"Host": "example.com"}).status_code == 403
    # the browser's question before a cross-site POST gets a yes for the site, a no for others
    ask = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    assert client.options("/v1/forward", headers={"Origin": SITE, **ask}).status_code == 200
    assert client.options("/v1/forward", headers={"Origin": "https://example.com", **ask}).status_code == 403


def test_without_a_forward_pass_the_route_says_so():
    client = TestClient(create_app(lambda: None))
    assert client.get("/v1/forward").status_code == 404
    assert client.post("/v1/forward", json={"ids": [1]}).status_code == 404


def test_the_printed_link():
    assert link(8765) == PAGE + "?engine=local"
    assert link(9000) == PAGE + "?engine=http://127.0.0.1:9000"
