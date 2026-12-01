from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Sequence

from pydantic import BaseModel, ConfigDict, Field

from ace.credibility_estimation.messages import ToolCall, Usage


class ProviderConfig(BaseModel):
    """Vendor-agnostic generation settings.

    Provider-specific knobs go in ``extra`` and are forwarded verbatim by the
    concrete provider (typically into the SDK's ``generation_config`` /
    request kwargs). ``temperature`` / ``top_p`` set to ``None`` are omitted
    from the request — required for models that reject sampling parameters
    (Claude Opus 4.7+ / Sonnet 5, OpenAI reasoning models).
    """

    model_config = ConfigDict(extra="forbid")

    model: str
    temperature: float | None = 0.1
    max_output_tokens: int | None = None
    top_p: float | None = None
    api_key: str | None = None
    # Retries of one request on transient errors (408/429/5xx, timeouts), with
    # backoff; handed to the SDK's own retry.
    max_retries: int = 3
    extra: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class ProviderResponse:
    text: str | None
    tool_calls: tuple[ToolCall, ...]
    usage: Usage
    finish_reason: str
    raw: Any = None
    grounding: dict[str, Any] | None = None
    """Search grounding from server-side tools (Gemini ``google_search``,
    Anthropic / OpenAI ``web_search``):
    ``{"queries": [...], "sources": [{"uri": ..., "title": ...}]}``."""


class LLMProvider(ABC):
    name: ClassVar[str]
    config: ProviderConfig

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @abstractmethod
    async def generate(
        self,
        messages: Sequence[Any],
        *,
        tools: Sequence[Any] = (),
        system: str | None = None,
    ) -> ProviderResponse:
        ...

    async def aclose(self) -> None:
        ...
