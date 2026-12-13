"""Export JSON Schemas.

    python -m glassbox.schema > ../schema/trace.schema.json
    python -m glassbox.schema internals > ../schema/internals.schema.json
"""
import json
import sys

from .trace import Internals, Trace


def _strip_property_titles(node):
    """Pydantic titles every property; code generators turn those into noise types. Keep model titles."""
    if isinstance(node, dict):
        if "prefixItems" in node:  # tuples: draft-07 form, which code generators understand
            node["items"] = node.pop("prefixItems")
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


def schema(kind: str = "trace") -> dict:
    model = {"trace": Trace, "internals": Internals}[kind]
    s = _strip_property_titles(model.model_json_schema(by_alias=True))
    s["$schema"] = "http://json-schema.org/draft-07/schema#"
    s["$id"] = f"https://github.com/Lagyamfi/glass-box/schema/{kind}.schema.json"
    return s


if __name__ == "__main__":
    json.dump(schema(sys.argv[1] if len(sys.argv) > 1 else "trace"), sys.stdout, indent=2)
    sys.stdout.write("\n")
