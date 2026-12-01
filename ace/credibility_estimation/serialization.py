from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from ace.credibility_estimation.messages import Message, ToolCall, ToolResult, Usage
from ace.credibility_estimation.providers.base import ProviderResponse


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, Message):
        d = asdict(value)
        d.pop("raw_content", None)
        return to_jsonable(d)
    if isinstance(value, (ToolCall, ToolResult, Usage)):
        return to_jsonable(asdict(value))
    if isinstance(value, ProviderResponse):
        return {
            "text": value.text,
            "tool_calls": to_jsonable(value.tool_calls),
            "usage": to_jsonable(value.usage),
            "finish_reason": value.finish_reason,
            "grounding": to_jsonable(value.grounding),
        }
    if is_dataclass(value):
        return to_jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    return str(value)
