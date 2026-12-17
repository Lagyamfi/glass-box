"""Plain HTTP shell for any container host (a GPU cluster, Kaskazi Endpoints, a laptop).

    GLASSBOX_MODEL=Qwen/Qwen3-4B uvicorn glassbox.serve.http:app --host 0.0.0.0 --port 8000

Set GLASSBOX_API_TOKEN to require `Authorization: Bearer <token>`. Routes mirror the Space's API, plus
/v1/forward (the forward-pass page's model, see glassbox.forward) when the shell is given one: on a laptop,
`python -m glassbox.serve.local` does that.
"""
from __future__ import annotations

import os
from dataclasses import asdict
from functools import lru_cache
from typing import Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ..engine import Engine, EngineError
from ..trace import Trace


class RecordRequest(BaseModel):
    scenario: dict
    variant: str | None = None


class InternalsRequest(BaseModel):
    trace: Trace
    focus: list[str] = []


class AblateRequest(BaseModel):
    trace: Trace
    call_id: str
    step: int


class ForwardRequest(BaseModel):
    ids: list[int]


def create_app(
    engine_factory: Callable[[], Engine],
    forward_factory: Callable[[], object] | None = None,
    origins: list[str] | None = None,
    origin_regex: str | None = None,
) -> FastAPI:
    """`forward_factory` returns a glassbox.forward.ForwardPass; without one, /v1/forward answers 404.
    `origins` / `origin_regex` say which web pages may call this server (default: GLASSBOX_CORS_ORIGINS, or any)."""
    app = FastAPI(title="Glass Box engine")
    if origins is None and origin_regex is None:
        origins = [o for o in os.environ.get("GLASSBOX_CORS_ORIGINS", "*").split(",") if o]
    app.add_middleware(CORSMiddleware, allow_origins=origins or [], allow_origin_regex=origin_regex,
                       allow_methods=["GET", "POST"], allow_headers=["*"])
    engine = lru_cache(maxsize=1)(engine_factory)
    forward_pass = lru_cache(maxsize=1)(forward_factory) if forward_factory else None

    def auth(authorization: str | None = Header(default=None)) -> None:
        token = os.environ.get("GLASSBOX_API_TOKEN")
        if token and authorization != f"Bearer {token}":
            raise HTTPException(401, "missing or wrong bearer token")

    def run(fn):
        try:
            return fn()
        except EngineError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/v1/info", dependencies=[Depends(auth)])
    def info():
        return asdict(engine().info())

    @app.post("/v1/record", dependencies=[Depends(auth)])
    def record(req: RecordRequest):
        return run(lambda: engine().record(req.scenario, req.variant).model_dump(by_alias=True, exclude_none=True))

    @app.post("/v1/internals", dependencies=[Depends(auth)])
    def internals(req: InternalsRequest):
        return run(lambda: engine().internals(req.trace, req.focus).model_dump(by_alias=True))

    @app.post("/v1/ablate", dependencies=[Depends(auth)])
    def ablate(req: AblateRequest):
        return run(lambda: engine().ablate(req.trace, req.call_id, req.step).model_dump(by_alias=True))

    def forward_or_404():
        if forward_pass is None:
            raise HTTPException(404, "this engine does not serve the forward pass")
        return forward_pass()

    @app.get("/v1/forward", dependencies=[Depends(auth)])
    def forward_info():
        return forward_or_404().info()

    @app.post("/v1/forward", dependencies=[Depends(auth)])
    def forward(req: ForwardRequest):
        from ..forward import pack

        fp = forward_or_404()
        return Response(run(lambda: pack(fp.run(req.ids))), media_type="application/octet-stream")

    return app


app = create_app(Engine)
