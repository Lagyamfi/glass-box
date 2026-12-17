"""The Glass Box engine on your own machine, for the forward-pass page.

    pip install -e ".[local]"
    python -m glassbox.serve.local

The first start downloads the forward-pass model (about 1.2 GB, kept in the Hugging Face cache). Then open the
link it prints: the page sends the token ids of what you type to this server instead of running the model in
the browser, and draws what comes back. Same graph and weights, so the same picture (the two runtimes round
slightly differently: 98.32% here against 98.28% in the browser on one example); a pass takes a fraction of a
second here where the browser needs seconds on a processor.

It listens on 127.0.0.1 only, so nothing outside this machine can reach it, and it answers only pages from
the Glass Box site or from this machine (see `guard`). Your browser may ask once whether the site may connect
to this device: that is this server.
"""
from __future__ import annotations

import argparse
import re
import time

from ..engine import Engine
from ..forward import MAX_TOKENS, ForwardPass, fetch
from .http import create_app

SITE = "https://lagyamfi.github.io"
PAGE = SITE + "/glass-box/forward-pass/"
PORT = 8765
LOOPBACK_ORIGIN = r"^http://(localhost|127\.0\.0\.1)(:\d+)?$"
LOOPBACK_HOST = re.compile(r"^(localhost|127\.0\.0\.1)(:\d+)?$")


def guard(app, origins: list[str]):
    """Refuse requests that did not come from this machine's own address or from an allowed page.

    CORS alone only hides the answer from other sites; this stops the work being done for them at all. The
    Host check stops a web page that points its own domain name at 127.0.0.1 (DNS rebinding).
    """
    allowed = set(origins)

    async def guarded(scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
            origin = headers.get("origin")
            ok_host = LOOPBACK_HOST.match(headers.get("host", ""))
            ok_origin = origin is None or origin in allowed or re.match(LOOPBACK_ORIGIN, origin)
            if not (ok_host and ok_origin):
                await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"text/plain")]})
                await send({"type": "http.response.body", "body": b"this engine only answers the Glass Box site and this machine"})
                return
        await app(scope, receive, send)

    return guarded


def build(forward_pass: ForwardPass, origins: list[str]):
    app = create_app(Engine, forward_factory=lambda: forward_pass, origins=origins, origin_regex=LOOPBACK_ORIGIN)
    return guard(app, origins)


def link(port: int, page: str = PAGE) -> str:
    return f"{page}?engine=" + ("local" if port == PORT else f"http://127.0.0.1:{port}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--model-dir", help="folder with glassbox-forward-pass.json and onnx/ (default: download from Hugging Face)")
    ap.add_argument("--graph", help="a forward-pass .onnx file to run as it is (used by the tests)")
    ap.add_argument("--threads", type=int, help="processor threads for a pass (default: all cores)")
    ap.add_argument("--allow-origin", action="append", default=[], help="another site that may use this engine")
    args = ap.parse_args(argv)

    import uvicorn

    if args.graph:
        forward_pass = ForwardPass(args.graph, {"source_model": "stand-in", "layer_num": 40, "attention_head_num": 16}, args.threads)
    else:
        if not args.model_dir:
            print("Getting the forward-pass model (about 1.2 GB the first time) ...", flush=True)
        forward_pass = ForwardPass.from_dir(args.model_dir or fetch(), args.threads)
    info = forward_pass.info()
    forward_pass.run([0] * 12)  # warm up, then time one pass so the number below is a steady one
    started = time.perf_counter()
    forward_pass.run([0] * 12)
    ms = (time.perf_counter() - started) * 1000
    print(f"Model: {info['model']} ({info['layers']} layers, {info['heads']} heads), up to {MAX_TOKENS} tokens a pass")
    print(f"One pass of 12 tokens here: {ms:.0f} ms on {info['threads']} threads")
    print(f"\nOpen  {link(args.port)}\n\nCtrl+C stops the engine; {PAGE}?engine=browser goes back to the browser.", flush=True)
    uvicorn.run(build(forward_pass, [SITE, *args.allow_origin]), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
