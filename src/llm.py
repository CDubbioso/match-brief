"""Structured JSON output that works on models without forced tool use.

Claude Sonnet 5.5 rejects tool_choice {"type": "tool"}. Instead the schema is sent
in output_config.format (JSON outputs), which constrains the reply to the schema.
"""

from __future__ import annotations

import copy
import json

from pydantic import BaseModel


def strict_schema(model: type[BaseModel]) -> dict:
    """Pydantic schema with additionalProperties: false on every object, as JSON outputs expect."""
    schema = copy.deepcopy(model.model_json_schema())

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                node.setdefault("additionalProperties", False)
            for key in ("minItems", "maxItems"):  # not supported by JSON outputs; Pydantic still enforces them
                node.pop(key, None)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    return schema


def json_call(client, *, model: str, system: str, messages: list, schema_model: type[BaseModel],
              max_tokens: int, effort: str | None = None):
    """Returns (validated pydantic object, response)."""
    output_config: dict = {"format": {"type": "json_schema", "schema": strict_schema(schema_model)}}
    if effort:
        output_config["effort"] = effort
    resp = client.messages.create(
        model=model, max_tokens=max_tokens, system=system, messages=messages, output_config=output_config,
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    return schema_model.model_validate(json.loads(text)), resp
