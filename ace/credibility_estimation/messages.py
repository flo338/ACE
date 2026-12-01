from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    user = "user"
    assistant = "assistant"
    system = "system"
    tool = "tool"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash((self.id, self.name))


@dataclass(frozen=True)
class ToolResult:
    tool_call_id: str
    name: str
    content: Any
    is_error: bool = False

    def __hash__(self) -> int:
        return hash((self.tool_call_id, self.name, self.is_error))


@dataclass(frozen=True)
class Message:
    role: Role
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    raw_content: Any = field(default=None, compare=False, repr=False)

    def __hash__(self) -> int:
        return hash(
            (self.role, self.content, self.tool_calls, self.tool_call_id, self.name)
        )


@dataclass(frozen=True)
class Usage:
    """Token accounting for one or more provider calls.

    ``cached_tokens`` is the portion of ``input_tokens`` served from the
    provider's prompt cache (a subset, not an addend); ``thinking_tokens`` are
    reasoning/"thoughts" tokens billed separately from the visible output.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cached_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.thinking_tokens

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            thinking_tokens=self.thinking_tokens + other.thinking_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
        )
