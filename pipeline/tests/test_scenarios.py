"""Every scenario file (and each of its variants) builds a working harness."""
import json
import pathlib
from datetime import date

import pytest

from glassbox.record import apply_variant, build_harness, fill_dates, sessions_of
from test_harness import Scripted

SCENARIOS = sorted((pathlib.Path(__file__).resolve().parents[1] / "scenarios").glob("*.json"))


def configs():
    for p in SCENARIOS:
        s = json.loads(p.read_text())
        yield pytest.param(s, id=p.stem)
        for v in s.get("variants", []):
            yield pytest.param(apply_variant(s, v["key"]), id=f"{p.stem}--{v['key']}")


@pytest.mark.parametrize("scenario", list(configs()))
def test_scenario_builds(scenario):
    if scenario["harness"].get("mcp"):
        pytest.importorskip("mcp")
    h = build_harness(Scripted([]), scenario, log=None)
    try:
        h.discover()
        assert all(isinstance(t, str) and t for turns in sessions_of(scenario) for t in turns)
        assert "{today}" not in h.base_prompt
        names = [t.name for t in h.tools]
        assert len(names) == len(set(names))
        if scenario["harness"].get("memory"):
            assert "remember" in names
    finally:
        for src in h.sources:
            src.close()


def test_fill_dates():
    assert fill_dates("Today is {weekday} {today}.", date(2026, 12, 15)) == "Today is Tuesday 2026-12-15."
