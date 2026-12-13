# Deploying the engine

The engine (`pipeline/glassbox/engine.py`) does all model work. Hosts only need a thin shell:

| Host | Shell | Files | How the website reaches it |
|---|---|---|---|
| Hugging Face Space (ZeroGPU) | `glassbox.serve.space` (Gradio) | `deploy/space/` | `VITE_GLASSBOX_BACKEND=space:Ghana-NLP/glass-box` |
| Any container host (Kaskazi Endpoints, cloud VM) | `glassbox.serve.http` (FastAPI) | `deploy/cluster/Dockerfile` | `VITE_GLASSBOX_BACKEND=http:https://your-host` |
| No backend (recorded traces only) | none | none | `VITE_GLASSBOX_BACKEND=static` (default) |

Both shells expose the same four operations with the same JSON (the trace formats in `schema/`):
`info`, `record`, `internals`, `ablate`. A test (`pipeline/tests/test_serve.py`) fails if they drift apart.

## Moving to a cluster

1. Build and push the image: run the **Engine image** workflow in GitHub Actions (pushes
   `ghcr.io/lagyamfi/glass-box-engine:<commit>`), or `docker build -f deploy/cluster/Dockerfile .`.
2. On the host, run it with a GPU, port 8000, and optionally `GLASSBOX_API_TOKEN`.
   On Kaskazi: create an Endpoint from the image with port 8000 (see the platform's endpoint guide).
3. Rebuild the website with `VITE_GLASSBOX_BACKEND=http:https://<endpoint-url>`.

A private endpoint needs a key, which must not live in a public website. Put a small proxy in front that
holds the key (or make the endpoint public with rate limits) before pointing the public site at it.

## Updating the Space

Change the commit hash in `deploy/space/requirements.txt` and upload the `deploy/space/` files to the Space.
