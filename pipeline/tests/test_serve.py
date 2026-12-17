"""The hosting shells: routes, auth, error mapping, and that both shells expose the same operations."""
import json
import pathlib
import re

import pytest
from fastapi.testclient import TestClient

from glassbox.engine import EngineError, EngineInfo, check_scenario
from glassbox.serve.http import create_app
from glassbox.trace import Ablation, Internals, Trace

ROOT = pathlib.Path(__file__).resolve().parents[2]
TRACE = json.loads((ROOT / "traces" / "accra-umbrella.json").read_text())


class FakeEngine:
    model_id = TRACE["model"]["id"]

    def info(self):
        return EngineInfo("test", self.model_id, "cpu", ["record", "internals", "ablate"], {})

    def record(self, scenario, variant=None):
        check_scenario(scenario)
        return Trace.model_validate(TRACE)

    def internals(self, trace, focus=None):
        return Internals(trace_id=trace.id, model_id=trace.model.id, lens_top_k=3, attention_top_k=5, calls=[])

    def ablate(self, trace, call_id, step):
        if call_id != "m2":
            raise EngineError("no model call")
        return Ablation(model_call_id=call_id, step=step, target="x", logprob=-0.1, effects=[])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("GLASSBOX_API_TOKEN", raising=False)
    return TestClient(create_app(FakeEngine))


def test_info_and_health(client):
    assert client.get("/health").json() == {"ok": True}
    assert client.get("/v1/info").json()["model"] == TRACE["model"]["id"]


def test_record_returns_a_valid_trace(client):
    r = client.post("/v1/record", json={"scenario": {"turns": ["Hi"], "harness": {"system_prompt": "x"}}})
    assert r.status_code == 200
    Trace.model_validate(r.json())


def test_engine_refusals_become_422(client):
    assert client.post("/v1/record", json={"scenario": {"turns": []}}).status_code == 422
    r = client.post("/v1/ablate", json={"trace": TRACE, "call_id": "nope", "step": 0})
    assert r.status_code == 422


def test_internals_and_ablate_accept_a_trace(client):
    assert client.post("/v1/internals", json={"trace": TRACE, "focus": ["m2@0"]}).json()["trace_id"] == TRACE["id"]
    assert client.post("/v1/ablate", json={"trace": TRACE, "call_id": "m2", "step": 3}).json()["step"] == 3


def test_bearer_token_is_enforced_when_set(monkeypatch):
    monkeypatch.setenv("GLASSBOX_API_TOKEN", "s3cret")
    c = TestClient(create_app(FakeEngine))
    assert c.get("/v1/info").status_code == 401
    assert c.get("/v1/info", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert c.get("/health").status_code == 200


def test_scenario_limits():
    with pytest.raises(EngineError):
        check_scenario({"turns": ["x" * 10_000]})
    with pytest.raises(EngineError):
        check_scenario({"turns": ["a", "b", "c", "d"]})


def test_both_shells_expose_the_same_operations():
    http = set(re.findall(r'@app\.(?:get|post)\("/v1/(\w+)"', (ROOT / "pipeline/glassbox/serve/http.py").read_text()))
    space = set(re.findall(r'api_name="(\w+)"', (ROOT / "pipeline/glassbox/serve/space.py").read_text())) - {"gpu_check"}
    # /v1/forward (the forward-pass page's model) is HTTP only: it is for a machine close to the browser
    assert http - {"forward"} == space == {"info", "record", "internals", "ablate"}


def test_public_scenarios_cannot_name_code_to_run():
    base = {"turns": ["Hi"], "harness": {"name": "x", "system_prompt": "x"}}
    for key, value in [("python", ["os:system"]), ("mcp", [{"module": "glassbox.servers.weather"}]), ("memory", True)]:
        with pytest.raises(EngineError, match="not allowed"):
            check_scenario({**base, "harness": {**base["harness"], key: value}})
    with pytest.raises(EngineError, match="sessions"):
        check_scenario({**base, "sessions": [["a"], ["b"]]})
    check_scenario({**base, "harness": {**base["harness"], "context": {"kind": "truncate", "budget": 500}}})
