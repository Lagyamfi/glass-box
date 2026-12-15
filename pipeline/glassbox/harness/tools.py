"""Where tools come from and how the harness runs them.

A tool source first *discovers* its tools (their names, descriptions and argument schemas; this is
what ends up in the model's tool menu), then *calls* them when the model asks. Sources:

- PythonTools: ordinary Python functions in this process.
- MockTools: canned results, for reproducible demos (results are labelled as mocked).
- McpTools (mcp.py): tools served by an MCP server; discovery and calls are real JSON-RPC exchanges.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable

from ..trace import McpMessage, ToolDef


@dataclass
class Outcome:
    content: Any
    source: str
    mocked: bool = False
    server: str | None = None
    messages: list[McpMessage] = field(default_factory=list)


@dataclass
class Discovery:
    tools: list[ToolDef]
    source: str
    server: str | None = None
    messages: list[McpMessage] = field(default_factory=list)


class ToolSource:
    source = "python"

    def discover(self) -> Discovery:
        raise NotImplementedError

    def call(self, name: str, arguments: dict) -> Outcome:
        raise NotImplementedError

    def close(self) -> None:
        pass


_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def tool_def(fn: Callable, description: str | None = None, params: dict[str, str] | None = None) -> ToolDef:
    """A ToolDef from a Python function's signature and docstring. `params` describes each argument."""
    props, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        prop: dict[str, Any] = {"type": _JSON.get(p.annotation if p.annotation is not inspect.Parameter.empty else str, "string")}
        if params and name in params:
            prop["description"] = params[name]
        props[name] = prop
        if p.default is inspect.Parameter.empty:
            required.append(name)
    doc = description or inspect.getdoc(fn) or fn.__name__
    return ToolDef(name=fn.__name__, description=doc.split("\n\n")[0],
                   parameters={"type": "object", "properties": props, "required": required})


class PythonTools(ToolSource):
    source = "python"

    def __init__(self, functions: list[Callable], defs: list[ToolDef] | None = None, server: str | None = None):
        self.functions = {f.__name__: f for f in functions}
        self.defs = defs or [tool_def(f) for f in functions]
        self.server = server

    def discover(self) -> Discovery:
        return Discovery(self.defs, self.source, self.server)

    def call(self, name, arguments):
        try:
            return Outcome(self.functions[name](**arguments), self.source, server=self.server)
        except Exception as e:  # the model sees the error, as it would in a real app
            return Outcome({"error": f"{type(e).__name__}: {e}"}, self.source, server=self.server)


class MockTools(ToolSource):
    """Canned results keyed on one argument, e.g. {"key": "city", "results": {"accra": {...}}}."""
    source = "mock"

    def __init__(self, defs: list[ToolDef], mocks: dict[str, dict]):
        self.defs, self.mocks = defs, mocks

    def discover(self) -> Discovery:
        return Discovery(self.defs, self.source)

    def call(self, name, arguments):
        mock = self.mocks.get(name, {})
        key = str(arguments.get(mock.get("key", ""), "")).strip().lower()
        result = mock.get("results", {}).get(key, mock.get("default", {"error": "unknown tool"}))
        return Outcome(result, self.source, mocked=True)
