from __future__ import annotations

from typing import Any, Iterable

from ace.credibility_estimation.tools.base import Tool


def _strip_unsupported_keys(schema: dict[str, Any]) -> dict[str, Any]:
    """Gemini's ``function_declarations.parameters`` is a subset of OpenAPI 3.0:
    it knows ``minimum``/``maximum`` and ``enum`` but rejects the keywords
    Pydantic emits for ``gt``/``lt`` (``exclusiveMinimum``/``exclusiveMaximum``)
    and for ``Literal`` (``const``).
    """
    unsupported = {
        "title",
        "$defs",
        "definitions",
        "additionalProperties",
        "examples",
        "multipleOf",
    }
    exclusive = {
        "exclusiveMinimum": ("minimum", 1),
        "exclusiveMaximum": ("maximum", -1),
    }

    def translate(node: dict[str, Any]) -> dict[str, Any]:
        node = dict(node)
        for key, (bound, step) in exclusive.items():
            if key in node:
                value = node.pop(key)
                if node.get("type") == "integer" and bound not in node:
                    node[bound] = value + step
        if "const" in node and "enum" not in node:
            node["enum"] = [node["const"]]
        node.pop("const", None)
        return node

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {
                k: walk(v) for k, v in translate(node).items() if k not in unsupported
            }
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def to_gemini_function_declarations(tools: Iterable[Tool]) -> list[dict[str, Any]]:
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        params = _strip_unsupported_keys(tool.json_schema())
        declarations.append(
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": params,
            }
        )
    return declarations


def to_anthropic_tools(tools: Iterable[Tool]) -> list[dict[str, Any]]:
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.json_schema(),
        }
        for tool in tools
    ]


def to_openai_function_tools(tools: Iterable[Tool]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.json_schema(),
        }
        for tool in tools
    ]
