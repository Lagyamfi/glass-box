"""Write traces/index.json: the traces the site can load, with what their cards on the home page show.

    python -m glassbox.index ../traces
"""
from __future__ import annotations

import json
import pathlib
import sys

from .trace import Trace


def build(folder: pathlib.Path) -> dict:
    entries = []
    for p in sorted(folder.glob("*.json")):
        if p.name == "index.json" or p.name.endswith(".internals.json"):
            continue
        t = Trace.model_validate_json(p.read_text())
        calls = [e for e in t.events if e.type == "model_call"]
        entries.append({
            "id": t.id, "title": t.title, "path": p.name, "fidelity": t.fidelity, "model": t.model.id,
            **({"variant": t.variant.model_dump()} if t.variant else {}),
            "attachments": [a.model_dump(exclude_none=True) for a in t.attachments],
            # what the home page shows on a run's card, so it needs only this file
            "topic": t.topic,
            "notice": t.notice[0].text if t.notice else None,
            "created": t.provenance.created,
            "model_calls": len(calls),
            "sessions": sum(e.type == "session_start" for e in t.events) or 1,
            "context": t.harness.context.model_dump(exclude_none=True) if t.harness.context else None,
            "memory": t.harness.memory,
            "tool_sources": sorted({e.source for e in t.events if e.type == "tool_discovery" and e.source != "memory"}),
        })
    return {"traces": entries}


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "../traces")
    (folder / "index.json").write_text(json.dumps(build(folder), indent=2) + "\n")
    print(f"wrote {folder / 'index.json'}")
