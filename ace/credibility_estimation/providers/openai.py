from __future__ import annotations

import json
import os
from typing import Any, ClassVar, Sequence

import openai

from ace.credibility_estimation.errors import ProviderError, RateLimitError
from ace.credibility_estimation.messages import Message, Role, ToolCall, Usage
from ace.credibility_estimation.providers.base import (
    LLMProvider,
    ProviderConfig,
    ProviderResponse,
)
from ace.credibility_estimation.tools.adapters import to_openai_function_tools
from ace.credibility_estimation.tools.base import Tool


class OpenAIProvider(LLMProvider):
    name: ClassVar[str] = "openai"

    def __init__(
        self,
        config: ProviderConfig,
        *,
        client: "openai.AsyncOpenAI | None" = None,
        builtin_tools: Sequence[dict[str, Any]] = (),
    ) -> None:
        """``builtin_tools`` are OpenAI's hosted tools (``web_search``,
        ``code_interpreter``, ...) as raw tool dicts. They are merged into the
        request alongside the function tools derived from the framework's
        :class:`Tool` registry. Use :meth:`web_search` for the common case.
        """
        super().__init__(config)
        self._builtin_tools: tuple[dict[str, Any], ...] = tuple(builtin_tools)
        if client is not None:
            self._client = client
            return
        api_key = config.api_key or os.environ.get("OPENAI_API_KEY")
        self._client = (
            openai.AsyncOpenAI(api_key=api_key, max_retries=config.max_retries)
            if api_key
            else openai.AsyncOpenAI(max_retries=config.max_retries)
        )

    @staticmethod
    def web_search(
        *,
        allowed_domains: Sequence[str] = (),
        search_context_size: str | None = None,
    ) -> dict[str, Any]:
        """Enable OpenAI's hosted web search tool.

        ``allowed_domains`` restricts results server-side (OpenAI has no
        block-list); ``search_context_size`` is ``"low"``/``"medium"``/``"high"``.
        """
        tool: dict[str, Any] = {"type": "web_search"}
        if allowed_domains:
            tool["filters"] = {"allowed_domains": list(allowed_domains)}
        if search_context_size is not None:
            tool["search_context_size"] = search_context_size
        return tool

    @staticmethod
    def code_interpreter() -> dict[str, Any]:
        return {"type": "code_interpreter", "container": {"type": "auto"}}

    async def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
        system: str | None = None,
    ) -> ProviderResponse:
        items = self._adapt_messages(messages)
        kwargs = self._build_request_kwargs(tools=tools, system=system)
        try:
            response = await self._client.responses.create(input=items, **kwargs)
        except openai.RateLimitError as exc:
            raise RateLimitError(
                f"openai.responses.create rate limited: {exc}"
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"openai.responses.create failed: {exc}") from exc
        return self._parse_response(response)

    @staticmethod
    def _adapt_messages(messages: Sequence[Message]) -> list[Any]:
        items: list[Any] = []
        for m in messages:
            if m.role == Role.system:
                continue
            if m.role == Role.tool:
                if m.tool_call_id is None:
                    raise ProviderError(
                        "tool Message must carry the originating tool_call_id"
                    )
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": m.tool_call_id,
                        "output": m.content or "",
                    }
                )
                continue
            if m.role == Role.assistant:
                native = getattr(m.raw_content, "output", None)
                if native:
                    items.extend(native)
                    continue
                if m.content:
                    items.append({"role": "assistant", "content": m.content})
                for call in m.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": call.id,
                            "name": call.name,
                            "arguments": json.dumps(call.args),
                        }
                    )
                continue
            items.append({"role": "user", "content": m.content or ""})
        return items

    def _build_request_kwargs(
        self,
        *,
        tools: Sequence[Tool],
        system: str | None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.config.model}
        if self.config.top_p is not None:
            kwargs["top_p"] = self.config.top_p
        if self.config.max_output_tokens is not None:
            kwargs["max_output_tokens"] = self.config.max_output_tokens
        if system:
            kwargs["instructions"] = system
        api_tools: list[dict[str, Any]] = []
        if tools:
            api_tools.extend(to_openai_function_tools(tools))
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

        for item in getattr(response, "output", None) or []:
            itype = getattr(item, "type", None)
            if itype == "message":
                for part in getattr(item, "content", None) or []:
                    if getattr(part, "type", None) != "output_text":
                        continue
                    text = getattr(part, "text", None)
                    if text:
                        text_parts.append(text)
                    for ann in getattr(part, "annotations", None) or []:
                        if getattr(ann, "type", None) == "url_citation":
                            url = getattr(ann, "url", None)
                            if url:
                                sources.append(
                                    {
                                        "uri": url,
                                        "title": getattr(ann, "title", "") or "",
                                    }
                                )
            elif itype == "function_call":
                raw_args = getattr(item, "arguments", None) or "{}"
                try:
                    args = (
                        json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    )
                except ValueError as exc:
                    raise ProviderError(
                        f"openai: unparseable function_call arguments: {raw_args!r}"
                    ) from exc
                tool_calls.append(
                    ToolCall(
                        id=getattr(item, "call_id", "") or "",
                        name=getattr(item, "name", "") or "",
                        args=dict(args or {}),
                    )
                )
            elif itype == "web_search_call":
                action = getattr(item, "action", None)
                query = getattr(action, "query", None)
                if query:
                    queries.append(str(query))

        usage_meta = getattr(response, "usage", None)
        input_details = getattr(usage_meta, "input_tokens_details", None)
        output_details = getattr(usage_meta, "output_tokens_details", None)
        completion = getattr(usage_meta, "output_tokens", 0) or 0
        reasoning = getattr(output_details, "reasoning_tokens", 0) or 0
        usage = Usage(
            # ``input_tokens`` already includes the cached portion.
            input_tokens=getattr(usage_meta, "input_tokens", 0) or 0,
            # ``output_tokens`` includes reasoning; split it out like Gemini does.
            output_tokens=max(completion - reasoning, 0),
            thinking_tokens=reasoning,
            cached_tokens=getattr(input_details, "cached_tokens", 0) or 0,
        )

        status = getattr(response, "status", None)
        if status == "incomplete":
            details = getattr(response, "incomplete_details", None)
            finish_reason = getattr(details, "reason", None) or "incomplete"
        elif tool_calls:
            finish_reason = "tool_use"
        else:
            finish_reason = "stop"

        grounding = (
            {"queries": queries, "sources": sources} if (queries or sources) else None
        )
        return ProviderResponse(
            text="".join(text_parts) if text_parts else None,
            tool_calls=tuple(tool_calls),
            usage=usage,
            finish_reason=finish_reason,
            raw=response,
            grounding=grounding,
        )

    async def aclose(self) -> None:
        await self._client.close()
