from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Iterator

from pydantic import BaseModel, ValidationError

from ace.credibility_estimation.errors import FatalError
from ace.credibility_estimation.messages import ToolResult


class Tool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    Args: ClassVar[type[BaseModel]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if inspect.isabstract(cls):
            return
        for attr in ("name", "description", "Args"):
            if not hasattr(cls, attr):
                raise TypeError(
                    f"Tool subclass {cls.__name__!r} is missing class attribute {attr!r}"
                )

    @abstractmethod
    async def _run(self, args: BaseModel) -> Any:
        """Run the tool. Return any JSON-serialisable value."""

    async def execute(self, raw_args: dict[str, Any]) -> ToolResult:
        """Validate ``raw_args``, await ``_run``, and return a :class:`ToolResult`.

        Any validation error or exception inside ``_run`` is captured into an
        error result rather than propagated — the agent loop relies on this
        contract to keep the conversation going.

        Raises:
            FatalError: Raised inside ``_run``; it stops the run instead.
        """
        try:
            parsed = self.Args.model_validate(raw_args)
        except ValidationError as exc:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                content={"error": "invalid_arguments", "detail": exc.errors()},
                is_error=True,
            )
        try:
            value = await self._run(parsed)
        except FatalError:
            raise
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                tool_call_id="",
                name=self.name,
                content={"error": type(exc).__name__, "detail": str(exc)},
                is_error=True,
            )
        return ToolResult(tool_call_id="", name=self.name, content=value)

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        return cls.Args.model_json_schema()


class ToolRegistry:
    def __init__(self, tools: "list[Tool] | tuple[Tool, ...] | None" = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or ():
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"unknown tool {name!r}") from exc

    def names(self) -> list[str]:
        return list(self._tools)

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __bool__(self) -> bool:
        return bool(self._tools)
