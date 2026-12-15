"""Record a Glass Box trace by running a scenario through a real open model.

    python -m glassbox.record scenarios/accra-umbrella.json --out ../traces/accra-umbrella.json

The scenario says what the app (harness) is: its system prompt, where its tools come from (mocked
results, Python functions, MCP servers), its context budget and policy, and whether it keeps memories.
`glassbox.harness` runs it; this module adds the model, optional sampled continuations, and writes
the trace. Every generated token is recorded with the model's top alternatives.

Scenario keys (all but `harness.name`, `harness.system_prompt` and `turns`/`sessions` are optional):

    harness.tools        tool definitions answered from `mock_tools` (reproducible, labelled as mocked)
    harness.python       ["module:function", ...] real Python functions offered as tools
    harness.mcp          [{"module": "glassbox.servers.weather", "env": {...}}, ...] MCP servers over stdio
    harness.context      {"kind": "truncate" | "compact", "budget": tokens, "summary_prompt": "..."}
    harness.memory       true, or {"items": ["..."]} to start with saved memories
    turns | sessions     one conversation, or several (each starts a fresh document)

In the system prompt, {today} and {weekday} become the recording date (for scenarios that call live
tools, so that "tomorrow" is a date the tool can answer for).
"""
from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import sys
from datetime import date

from . import __version__
from .harness import Harness, LocalModel, Memory, MockTools, PythonTools, tool_def
from .harness.loop import now_iso
from .trace import ContextPolicy, ModelCall, Provenance, Sample, ToolDef, Trace, Variant


def _python_tools(specs: list[str]) -> PythonTools:
    fns, defs = [], []
    for spec in specs:
        module_name, fn_name = spec.split(":")
        module = importlib.import_module(module_name)
        fn = getattr(module, fn_name)
        fns.append(fn)
        defs.append(tool_def(fn, params=getattr(module, "PARAMS", None)))
    return PythonTools(fns, defs, server=", ".join(sorted({s.split(":")[0] for s in specs})))


def fill_dates(text: str, today: date | None = None) -> str:
    today = today or date.today()
    return text.replace("{today}", today.isoformat()).replace("{weekday}", today.strftime("%A"))


def build_harness(model, scenario: dict, log=sys.stderr) -> Harness:
    """A Harness configured from a scenario dict (see the module docstring)."""
    h = scenario["harness"]
    sources = []
    if h.get("tools"):
        sources.append(MockTools([ToolDef(**t) for t in h["tools"]], scenario.get("mock_tools", {})))
    if h.get("python"):
        sources.append(_python_tools(h["python"]))
    for server in h.get("mcp", []):
        from .harness.mcp import python_server

        sources.append(python_server(server["module"], server.get("name"), server.get("env")))
    memory = None
    if h.get("memory"):
        memory = Memory(h["memory"].get("items") if isinstance(h["memory"], dict) else None)
    context = ContextPolicy(**h["context"]) if h.get("context") else None
    return Harness(model, h["name"], fill_dates(h["system_prompt"]), sources, context=context, memory=memory, log=log)


def sessions_of(scenario: dict) -> list[list[str]]:
    return scenario.get("sessions") or [scenario["turns"]]


class Recorder:
    def __init__(self, model_id: str, dtype: str = "fp32", max_new_tokens: int = 160, loaded=None):
        self.model = LocalModel(model_id, dtype, max_new_tokens, loaded=loaded)
        self.model_id = model_id

    def run(self, scenario: dict) -> Trace:
        harness = build_harness(self.model, scenario)
        events = harness.run(sessions_of(scenario))
        if cfg := scenario.get("samples"):
            call = self._sample_target(events, cfg)
            if call is not None:
                call.samples = self.samples(call.input.text, cfg)
        return Trace(
            id=scenario["id"], title=scenario["title"], fidelity=1,
            variant=Variant(**scenario["variant"]) if scenario.get("variant") else None,
            provenance=Provenance(kind="recorded", source=f"glassbox-recorder {__version__}", created=now_iso(),
                                  notes=scenario.get("notes", [])),
            model=self.model.info(),
            harness=harness.info(),
            events=events,
        )

    @staticmethod
    def _sample_target(events: list, cfg: dict) -> ModelCall | None:
        """The first answer (not a tool call) in turn `cfg.turn`, after a tool result if `after_tool`."""
        used_tool = False
        for e in events:
            if e.type == "tool_result":
                used_tool = True
            if e.type == "user_message":
                used_tool = False
            if (e.type == "model_call" and e.turn == cfg["turn"] and e.purpose == "reply"
                    and e.output.stop_reason != "tool_use" and used_tool == cfg.get("after_tool", False)):
                return e
        return None

    def samples(self, document: str, cfg: dict) -> list[Sample]:
        out = []
        for temp in cfg["temperatures"]:
            for seed in cfg["seeds"]:
                self.model.torch.manual_seed(seed)
                c = self.model.complete(document, temperature=temp, max_new=cfg["max_tokens"])
                out.append(Sample(temperature=temp, seed=seed, max_tokens=cfg["max_tokens"], text=c.text,
                                  truncated=not c.hit_end))
        return out


def apply_variant(scenario: dict, key: str) -> dict:
    """A copy of the scenario with one variant's tool results swapped in (and its turns, if limited)."""
    v = next((v for v in scenario.get("variants", []) if v["key"] == key), None)
    if v is None:
        raise SystemExit(f"no variant {key!r} in scenario {scenario['id']}")
    out = json.loads(json.dumps(scenario))
    for tool, results in v.get("mock_overrides", {}).items():
        out["mock_tools"][tool]["results"].update(results)
    out["harness"].update(v.get("harness_overrides", {}))
    if v.get("sessions"):
        out["sessions"] = v["sessions"]
    if v.get("turns"):
        out["turns"] = out["turns"][: v["turns"]]
    out.pop("samples", None)
    out.pop("variants", None)
    out["id"] = f"{scenario['id']}--{key}"
    out["variant"] = {"of": scenario["id"], "change": v["change"], "key": key}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario", type=pathlib.Path)
    ap.add_argument("--model", default="ibm-granite/granite-4.0-1b")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--variant", help="record a what-if variant declared in the scenario, by key")
    a = ap.parse_args(argv)
    scenario = json.loads(a.scenario.read_text())
    if a.variant:
        scenario = apply_variant(scenario, a.variant)
    trace = Recorder(a.model, a.dtype).run(scenario)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(trace.model_dump_json(by_alias=True, exclude_none=True))
    print(f"wrote {a.out} ({a.out.stat().st_size // 1024} KB)", file=sys.stderr)


if __name__ == "__main__":
    main()
