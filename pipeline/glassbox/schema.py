"""Export the trace JSON Schema: python -m glassbox.schema > ../schema/trace.schema.json"""
import json
import sys

from .trace import Trace


def _strip_property_titles(node):
    """Pydantic titles every property; code generators turn those into noise types. Keep model titles."""
    if isinstance(node, dict):
        props = node.get("properties")
        if isinstance(props, dict):
            for p in props.values():
                if isinstance(p, dict):
                    p.pop("title", None)
        for v in node.values():
            _strip_property_titles(v)
    elif isinstance(node, list):
        for v in node:
            _strip_property_titles(v)
    return node


def schema() -> dict:
    s = _strip_property_titles(Trace.model_json_schema(by_alias=True))
    s["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    s["$id"] = "https://github.com/Lagyamfi/glass-box/schema/trace.schema.json"
    return s


if __name__ == "__main__":
    json.dump(schema(), sys.stdout, indent=2)
    sys.stdout.write("\n")
