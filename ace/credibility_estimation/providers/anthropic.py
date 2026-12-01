from __future__ import annotations

import os
from typing import Any, ClassVar, Sequence

import anthropic

from ace.credibility_estimation.errors import ProviderError, RateLimitError
from ace.credibility_estimation.messages import Message, Role, ToolCall, Usage
from ace.credibility_estimation.providers.base import (
    LLMProvider,
    ProviderConfig,
    ProviderResponse,
)
from ace.credibility_estimation.tools.adapters import to_anthropic_tools
from ace.credibility_estimation.tools.base import Tool


class AnthropicProvider(LLMProvider):
    name: ClassVar[str] = "anthropic"

    DEFAULT_MAX_TOKENS: ClassVar[int] = 16_000
    """``max_tokens`` is mandatory on the Messages API; used when
    ``ProviderConfig.max_output_tokens`` is unset. It caps thinking + text."""

    CACHE_CONTROL: ClassVar[dict[str, str]] = {"type": "ephemeral"}
    """Prompt caching, on for every request: a breakpoint on the system prompt
    caches tools + system across runs that share them, and the top-level
    (automatic) breakpoint caches the growing conversation of one agent loop.
    ``extra={"cache_control": ...}`` overrides both, e.g. ``"ttl": "1h"``."""

    MAX_PAUSE_TURN_CONTINUATIONS: ClassVar[int] = 5
    """How often a ``pause_turn`` (server-side tool loop hit its iteration
    limit) is transparently resumed inside one :meth:`generate` call."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        client: "anthropic.AsyncAnthropic | None" = None,
        builtin_tools: Sequence[dict[str, Any]] = (),
    ) -> None:
        """``builtin_tools`` are Anthropic's server-side tools (``web_search``,
        ``web_fetch``, ``code_execution``) as raw tool dicts. They are merged
        into the request alongside the function tools derived from the
        framework's :class:`Tool` registry. Use :meth:`web_search` /
        :meth:`web_fetch` for the common cases.
        """
        super().__init__(config)
        self._builtin_tools: tuple[dict[str, Any], ...] = tuple(builtin_tools)
        if client is not None:
            self._client = client
            return
        api_key = config.api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._client = (
            anthropic.AsyncAnthropic(api_key=api_key, max_retries=config.max_retries)
            if api_key
            else anthropic.AsyncAnthropic(max_retries=config.max_retries)
        )

    @staticmethod
    def web_search(
        *,
        blocked_domains: Sequence[str] = (),
        allowed_domains: Sequence[str] = (),
        max_uses: int | None = None,
        version: str = "20260209",
    ) -> dict[str, Any]:
        """Enable Anthropic's server-side web search tool.

        ``version`` ``20260209`` (dynamic filtering) needs Opus 4.6+ / Sonnet
        4.6+; pass ``"20250305"`` for older models. ``blocked_domains`` and
        ``allowed_domains`` are mutually exclusive on the API.
        """
        tool: dict[str, Any] = {"type": f"web_search_{version}", "name": "web_search"}
        if blocked_domains:
            tool["blocked_domains"] = list(blocked_domains)
        if allowed_domains:
            tool["allowed_domains"] = list(allowed_domains)
        if max_uses is not None:
            tool["max_uses"] = max_uses
        return tool

    @staticmethod
    def web_fetch(
        *,
        max_uses: int | None = None,
        max_content_tokens: int | None = None,
        version: str = "20260209",
    ) -> dict[str, Any]:
        """Enable Anthropic's server-side URL fetch tool (fetches URLs already
        present in the conversation)."""
        tool: dict[str, Any] = {"type": f"web_fetch_{version}", "name": "web_fetch"}
        if max_uses is not None:
            tool["max_uses"] = max_uses
        if max_content_tokens is not None:
            tool["max_content_tokens"] = max_content_tokens
        return tool

    @staticmethod
    def code_execution(*, version: str = "20260521") -> dict[str, Any]:
        return {"type": f"code_execution_{version}", "name": "code_execution"}

    async def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
        system: str | None = None,
    ) -> ProviderResponse:
        params = self._adapt_messages(messages)
        kwargs = self._build_request_kwargs(tools=tools, system=system)
        usage_total = Usage()
        for _ in range(self.MAX_PAUSE_TURN_CONTINUATIONS + 1):
            try:
                response = await self._client.messages.create(messages=params, **kwargs)
            except anthropic.RateLimitError as exc:
                raise RateLimitError(
                    f"anthropic.messages.create rate limited: {exc}"
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise ProviderError(f"anthropic.messages.create failed: {exc}") from exc
            parsed = self._parse_response(response)
            usage_total = usage_total + parsed.usage
            if parsed.finish_reason != "pause_turn":
                return ProviderResponse(
                    text=parsed.text,
                    tool_calls=parsed.tool_calls,
                    usage=usage_total,
                    finish_reason=parsed.finish_reason,
                    raw=parsed.raw,
                    grounding=parsed.grounding,
                )
            params = [*params, {"role": "assistant", "content": response.content}]
        raise ProviderError(
            "anthropic.messages.create: turn still paused after "
            f"{self.MAX_PAUSE_TURN_CONTINUATIONS} continuations"
        )

    @staticmethod
    def _adapt_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
        params: list[dict[str, Any]] = []
        for m in messages:
            if m.role == Role.system:
                # System prompt is a top-level request field, not a turn.
                continue
            if m.role == Role.tool:
                if m.tool_call_id is None:
                    raise ProviderError(
                        "tool Message must carry the originating tool_call_id"
                    )
                block = {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content or "",
                }
                if params and params[-1].get("_tool_results"):
                    params[-1]["content"].append(block)
                else:
                    params.append(
                        {"role": "user", "content": [block], "_tool_results": True}
                    )
                continue
            if m.role == Role.assistant:
                # Reuse the native content so thinking blocks round-trip intact.
                native = getattr(m.raw_content, "content", None)
                if native:
                    params.append({"role": "assistant", "content": list(native)})
                    continue
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for call in m.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": dict(call.args),
                        }
                    )
                if blocks:
                    params.append({"role": "assistant", "content": blocks})
                continue
            params.append({"role": "user", "content": m.content or ""})
        for p in params:
            p.pop("_tool_results", None)
        return params

    def _build_request_kwargs(
        self,
        *,
        tools: Sequence[Tool],
        system: str | None,
    ) -> dict[str, Any]:
        # Both breakpoints share one TTL: a longer-lived entry may not follow
        # a shorter one.
        cache_control = self.config.extra.get("cache_control", self.CACHE_CONTROL)
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_output_tokens or self.DEFAULT_MAX_TOKENS,
            "cache_control": cache_control,
        }
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        if self.config.top_p is not None:
            kwargs["top_p"] = self.config.top_p
        if system:
            kwargs["system"] = [
                {"type": "text", "text": system, "cache_control": cache_control}
            ]
        api_tools: list[dict[str, Any]] = []
        if tools:
            api_tools.extend(to_anthropic_tools(tools))
        api_tools.extend(self._builtin_tools)
        if api_tools:
            kwargs["tools"] = api_tools
        kwargs.update(self.config.extra)
        return kwargs

    @staticmethod
    def _parse_response(response: Any) -> ProviderResponse:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        queries: list[str] = []
        sources: list[dict[str, str]] = []

        for block in getattr(response, "content", None) or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                text = getattr(block, "text", None)
                if text:
                    text_parts.append(text)
            elif btype == "tool_use":
                args = getattr(block, "input", None) or {}
                tool_calls.append(
                    ToolCall(
                        id=getattr(block, "id", "") or "",
                        name=getattr(block, "name", "") or "",
                        args=dict(args),
                    )
                )
            elif btype == "server_tool_use":
                query = (getattr(block, "input", None) or {}).get("query")
                if query:
                    queries.append(str(query))
            elif btype == "web_search_tool_result":
                # A success ``content`` is a list of results; an error is a
                # single object — only the list carries sources.
                content = getattr(block, "content", None)
                if isinstance(content, list):
                    for result in content:
                        url = getattr(result, "url", None)
                        if url:
                            sources.append(
                                {
                                    "uri": url,
                                    "title": getattr(result, "title", "") or "",
                                }
                            )

        usage_meta = getattr(response, "usage", None)
        uncached = getattr(usage_meta, "input_tokens", 0) or 0
        cache_read = getattr(usage_meta, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(usage_meta, "cache_creation_input_tokens", 0) or 0
        usage = Usage(
            # Anthropic reports uncached / cache-read / cache-write separately;
            # the canonical ``input_tokens`` is the whole prompt.
            input_tokens=uncached + cache_read + cache_write,
            output_tokens=getattr(usage_meta, "output_tokens", 0) or 0,
            thinking_tokens=0,
            cached_tokens=cache_read,
        )

        grounding = (
            {"queries": queries, "sources": sources} if (queries or sources) else None
        )
        return ProviderResponse(
            text="".join(text_parts) if text_parts else None,
            tool_calls=tuple(tool_calls),
            usage=usage,
            finish_reason=str(getattr(response, "stop_reason", None) or "stop"),
            raw=response,
            grounding=grounding,
        )

    async def aclose(self) -> None:
        await self._client.close()
