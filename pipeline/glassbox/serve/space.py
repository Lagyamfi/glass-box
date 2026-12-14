"""Hugging Face Space shell (Gradio + ZeroGPU). The Space's app.py is just:

    from glassbox.serve.space import demo
    demo.launch()

Each API function takes and returns JSON strings in the trace formats, so the website (or any
client) calls the same operations as on the HTTP shell: info, record, internals, ablate.
"""
from __future__ import annotations

import json
import traceback
from dataclasses import asdict

import spaces  # must be imported before torch initialises CUDA

import gradio as gr

from ..engine import Engine, EngineError
from ..trace import Trace

ENGINE = Engine(device="cuda")  # placed on GPU at start-up, as ZeroGPU recommends


def _guard(fn, *args):
    """Run an engine call; turn failures into messages API callers can read (ZeroGPU hides raw errors)."""
    try:
        return fn(*args)
    except EngineError as e:
        raise gr.Error(str(e)) from e
    except Exception as e:  # noqa: BLE001 - report, then fail the call
        traceback.print_exc()
        raise gr.Error(f"engine failure: {type(e).__name__}: {str(e)[:300]}") from e


def info() -> str:
    return json.dumps(asdict(ENGINE.info()))


@spaces.GPU(duration=120)
def record(scenario_json: str, variant: str = "") -> str:
    return _guard(lambda: ENGINE.record(json.loads(scenario_json), variant or None)
                  .model_dump_json(by_alias=True, exclude_none=True))


@spaces.GPU(duration=90)
def internals(trace_json: str, focus_csv: str = "") -> str:
    focus = [f.strip() for f in focus_csv.split(",") if f.strip()]
    return _guard(lambda: ENGINE.internals(Trace.model_validate_json(trace_json), focus).model_dump_json(by_alias=True))


@spaces.GPU(duration=60)
def ablate(trace_json: str, call_id: str, step: int) -> str:
    return _guard(lambda: ENGINE.ablate(Trace.model_validate_json(trace_json), call_id, int(step)).model_dump_json(by_alias=True))


@spaces.GPU(duration=10)
def gpu_check() -> str:
    """Diagnostic: confirms a GPU can be allocated, without touching the engine."""
    import torch

    return json.dumps({"cuda": torch.cuda.is_available(),
                       "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       "model_device": str(ENGINE.loaded.model.device)})


with gr.Blocks(title="Glass Box engine") as demo:
    gr.Markdown(
        "# Glass Box engine\n"
        "The compute backend for [Glass Box](https://lagyamfi.github.io/glass-box/), an explainer of what "
        "happens inside an AI assistant. It runs a small open model and returns its internals as JSON.\n\n"
        "API: `info`, `record`, `internals`, `ablate`. Source: https://github.com/Lagyamfi/glass-box"
    )
    out = gr.JSON(label="Engine")
    gr.Button("Show engine info").click(lambda: json.loads(info()), outputs=out)
    gr.api(info, api_name="info")
    gr.api(record, api_name="record")
    gr.api(internals, api_name="internals")
    gr.api(ablate, api_name="ablate")
    gr.api(gpu_check, api_name="gpu_check")  # diagnostic, Space only
