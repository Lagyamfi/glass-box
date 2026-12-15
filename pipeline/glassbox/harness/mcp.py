"""Tools served by an MCP server, used through the official MCP Python SDK over stdio.

The harness is the MCP *client*: it starts the server as a subprocess, initialises the session, asks
for the tool list (tools/list), and forwards the model's tool calls (tools/call). Every JSON-RPC
message is recorded, so a trace shows exactly what MCP adds: a standard way for the app to find and
run tools. The model never talks to the server; it only sees the tool menu and the results.
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
from typing import Any

from ..trace import McpMessage, ToolDef
from .tools import Discovery, Outcome, ToolSource


class _Tap:
    """Wraps an SDK stream and records each JSON-RPC message that passes through it."""

    def __init__(self, stream, direction: str, log: list[McpMessage]):
        self.stream, self.direction, self.log = stream, direction, log

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def _record(self, item) -> None:
        msg = getattr(item, "message", None)
        if msg is not None:
            payload = msg.model_dump(by_alias=True, exclude_none=True, mode="json")
            self.log.append(McpMessage(direction=self.direction, payload=payload))

    async def send(self, item):
        self._record(item)
        await self.stream.send(item)

    async def receive(self):
        item = await self.stream.receive()
        self._record(item)
        return item

    def __aiter__(self):
        return self

    async def __anext__(self):
        import anyio

        try:
            return await self.receive()
        except anyio.EndOfStream:
            raise StopAsyncIteration

    async def __aenter__(self):
        await self.stream.__aenter__()
        return self

    async def __aexit__(self, *exc):
        return await self.stream.__aexit__(*exc)


def _content(result) -> Any:
    """A tools/call result as the harness passes it on: parsed JSON when the text is JSON."""
    texts = [c.text for c in result.content if getattr(c, "type", None) == "text"]
    text = "\n".join(texts)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text


class McpTools(ToolSource):
    source = "mcp"

    def __init__(self, name: str, command: str, args: list[str], env: dict[str, str] | None = None, timeout: float = 30):
        # The SDK starts servers with a minimal environment; anything else they need is passed explicitly.
        self.name, self.command, self.args, self.env, self.timeout = name, command, args, env, timeout
        self.log: list[McpMessage] = []
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._requests: asyncio.Queue | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._serving = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        if not self._ready.wait(timeout) or self._error:
            raise RuntimeError(f"MCP server {name!r} did not start: {self._error}")

    async def _serve(self) -> None:
        # One task enters and exits the SDK's contexts (its cancel scopes require that); work arrives on a queue.
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._requests = asyncio.Queue()
        try:
            params = StdioServerParameters(command=self.command, args=self.args, env=self.env)
            async with stdio_client(params) as (read, write):
                async with ClientSession(_Tap(read, "from_server", self.log), _Tap(write, "to_server", self.log)) as session:
                    await session.initialize()
                    self._ready.set()
                    while True:
                        job = await self._requests.get()
                        if job is None:
                            return
                        fn, fut = job
                        try:
                            fut.set_result(await fn(session))
                        except BaseException as e:  # hand the error to the waiting caller
                            fut.set_exception(e)
        except BaseException as e:
            self._error = e
            self._ready.set()

    def _run(self, fn):
        fut: asyncio.Future = self._loop.create_future()
        self._loop.call_soon_threadsafe(self._requests.put_nowait, (fn, fut))
        return asyncio.run_coroutine_threadsafe(asyncio.wait_for(asyncio.shield(fut), self.timeout), self._loop).result()

    def discover(self) -> Discovery:
        listed = self._run(lambda s: s.list_tools())
        tools = [ToolDef(name=t.name, description=t.description or "", parameters=_schema(t)) for t in listed.tools]
        # Everything so far: the initialize handshake and tools/list both belong to discovery.
        return Discovery(tools, self.source, self.name, list(self.log))

    def call(self, name, arguments):
        start = len(self.log)
        result = self._run(lambda s: s.call_tool(name, arguments))
        content = _content(result)
        if getattr(result, "is_error", False) or getattr(result, "isError", False):
            content = {"error": content}
        return Outcome(content, self.source, server=self.name, messages=list(self.log[start:]))

    def close(self) -> None:
        if self._requests is not None:
            self._loop.call_soon_threadsafe(self._requests.put_nowait, None)
            try:
                self._serving.result(self.timeout)
            except Exception:
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(self.timeout)


def _schema(tool) -> dict:
    schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {}
    # Python-generated schemas carry titles the model does not need; keep the menu like a hand-written one.
    schema = json.loads(json.dumps(schema))
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    return schema


def python_server(module: str, name: str | None = None, env: dict[str, str] | None = None) -> McpTools:
    """Start one of Glass Box's MCP servers (a module with an MCPServer) with this Python."""
    import os
    from mcp.client.stdio import get_default_environment

    pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    full = {**get_default_environment(), "PYTHONPATH": pkg_root, **(env or {})}
    return McpTools(name or module.rsplit(".", 1)[-1], sys.executable, ["-m", module], env=full)
