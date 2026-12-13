---
title: Glass Box engine
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Compute backend for Glass Box (model internals as JSON)
models:
  - Qwen/Qwen3-4B
---

# Glass Box engine

Compute backend for [Glass Box](https://lagyamfi.github.io/glass-box/), an interactive explainer of what
happens inside an AI assistant. It runs Qwen3-4B on ZeroGPU and returns traces and model internals as JSON.

This Space is a thin shell. All logic lives in the `glassbox` package in
[github.com/Lagyamfi/glass-box](https://github.com/Lagyamfi/glass-box) (see `pipeline/glassbox/engine.py`),
installed here at the commit pinned in `requirements.txt`. The same engine runs as a plain HTTP server in a
container on any GPU host (`deploy/cluster/`).
