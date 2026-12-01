from __future__ import annotations

import json
import os
from typing import Any, ClassVar, Sequence

from google import genai
from google.genai import types

from ace.credibility_estimation.errors import ProviderError
from ace.credibility_estimation.messages import Message, Role, ToolCall, Usage
from ace.credibility_estimation.tools.adapters import to_gemini_function_declarations
from ace.credibility_estimation.tools.base import Tool
from ace.credibility_estimation.providers.base import (
    LLMProvider,
    ProviderConfig,
    ProviderResponse,
)


def _content_to_jsonable(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.lstrip()
        if stripped.startswith(("{", "[")):
            try:
                return json.loads(value)
            except (TypeError, ValueError):
                return value
        return value
    if value is None or isinstance(value, (bool, int, float, list, dict)):
        return value
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return str(value)


class GeminiProvider(LLMProvider):
    name: ClassVar[str] = "gemini"

    def __init__(
        self,
        config: ProviderConfig,
        *,
        client: "genai.Client | None" = None,
        builtin_tools: Sequence[types.Tool] = (),
    ) -> None:
        """``builtin_tools`` are Gemini's server-side tools (``google_search``,
        ``code_execution``, ``url_context``). They are merged into the request
        alongside any function declarations derived from the framework's
        :class:`Tool` registry. Use :meth:`google_search` / :meth:`url_context`
        / :meth:`code_execution` for the common cases.
        """
        super().__init__(config)
        self._builtin_tools: tuple[types.Tool, ...] = tuple(builtin_tools)
        if client is not None:
            self._client = client
            return
        api_key = (
            config.api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        # Without retry options the SDK makes a single attempt, so one 503
        # would fail the whole agent run.
        http_options = types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=config.max_retries + 1)
        )
        self._client = (
            genai.Client(api_key=api_key, http_options=http_options)
            if api_key
            else genai.Client(http_options=http_options)
        )

    @staticmethod
    def google_search(*, exclude_domains: Sequence[str] = ()) -> types.Tool:
        return types.Tool(
            google_search=types.GoogleSearch(
                exclude_domains=list(exclude_domains) or None
            )
        )

    @staticmethod
    def url_context() -> types.Tool:
        return types.Tool(url_context=types.UrlContext())

    @staticmethod
    def code_execution() -> types.Tool:
        return types.Tool(code_execution=types.ToolCodeExecution())

    async def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
        system: str | None = None,
    ) -> ProviderResponse:
        contents = self._adapt_messages(messages)
        gen_config = self._build_generation_config(tools=tools, system=system)
        try:
            response = await self._client.aio.models.generate_content(
                model=self.config.model,
                contents=contents,
                config=gen_config,
            )
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"gemini.generate_content failed: {exc}") from exc
        return self._parse_response(response)

    @staticmethod
    def _adapt_messages(messages: Sequence[Message]) -> list[types.Content]:
        contents: list[types.Content] = []
        for m in messages:
            if m.role == Role.system:
                # System instruction is passed via GenerateContentConfig, not
                # as a content turn.
                continue
            if m.role == Role.tool:
                if m.name is None:
                    raise ProviderError(
                        "tool Message must carry the originating tool's name"
                    )
                part = types.Part.from_function_response(
                    name=m.name,
                    response={"result": _content_to_jsonable(m.content)},
                )
                contents.append(types.Content(role="user", parts=[part]))
                continue
            role = "model" if m.role == Role.assistant else "user"
            # For assistant turns with tool calls, use the original Gemini Content
            # directly so thought_signature on function_call parts is preserved.
            if m.role == Role.assistant and m.tool_calls and m.raw_content is not None:
                try:
                    native = m.raw_content.candidates[0].content
                    if native is not None:
                        contents.append(native)
                        continue
                except (AttributeError, IndexError):
                    pass
            parts: list[types.Part] = []
            if m.content:
                parts.append(types.Part.from_text(text=m.content))
            for call in m.tool_calls:
                parts.append(
                    types.Part.from_function_call(name=call.name, args=call.args)
                )
            contents.append(
                types.Content(role=role, parts=parts or [types.Part.from_text(text="")])
            )
        return contents

    def _build_generation_config(
        self,
        *,
        tools: Sequence[Tool],
        system: str | None,
    ) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {}
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        if self.config.max_output_tokens is not None:
            kwargs["max_output_tokens"] = self.config.max_output_tokens
        if self.config.top_p is not None:
            kwargs["top_p"] = self.config.top_p
        if system:
            kwargs["system_instruction"] = system
        gen_tools: list[types.Tool] = []
        if tools:
            declarations = to_gemini_function_declarations(tools)
            gen_tools.append(types.Tool(function_declarations=declarations))
        gen_tools.extend(self._builtin_tools)
        if gen_tools:
            kwargs["tools"] = gen_tools
        kwargs.update(self.config.extra)
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _parse_response(response: Any) -> ProviderResponse:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        finish_reason = "stop"

        candidates = getattr(response, "candidates", None) or []
        for idx, candidate in enumerate(candidates):
            if getattr(candidate, "finish_reason", None) is not None:
                finish_reason = str(candidate.finish_reason)
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for pidx, part in enumerate(parts):
                func_call = getattr(part, "function_call", None)
                if func_call is not None:
                    args = getattr(func_call, "args", None) or {}
                    args = dict(args) if not isinstance(args, dict) else args
                    tool_calls.append(
                        ToolCall(
                            id=f"call_{idx}_{pidx}",
                            name=getattr(func_call, "name", "") or "",
                            args=args,
                        )
                    )
                    continue
                text = getattr(part, "text", None)
                if text:
                    text_parts.append(text)

        usage_meta = getattr(response, "usage_metadata", None)
        usage = Usage(
            input_tokens=getattr(usage_meta, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage_meta, "candidates_token_count", 0) or 0,
            thinking_tokens=getattr(usage_meta, "thoughts_token_count", 0) or 0,
            cached_tokens=getattr(usage_meta, "cached_content_token_count", 0) or 0,
        )

        return ProviderResponse(
            text="".join(text_parts) if text_parts else None,
            tool_calls=tuple(tool_calls),
            usage=usage,
            finish_reason=finish_reason,
            raw=response,
            grounding=GeminiProvider._extract_grounding(candidates),
        )

    @staticmethod
    def _extract_grounding(candidates: Sequence[Any]) -> dict[str, Any] | None:
        queries: list[str] = []
        sources: list[dict[str, str]] = []
        for candidate in candidates:
            meta = getattr(candidate, "grounding_metadata", None)
            if meta is None:
                continue
            queries.extend(getattr(meta, "web_search_queries", None) or [])
            for chunk in getattr(meta, "grounding_chunks", None) or []:
                web = getattr(chunk, "web", None)
                if web is None:
                    continue
                uri = getattr(web, "uri", None)
                if uri:
                    sources.append(
                        {"uri": uri, "title": getattr(web, "title", "") or ""}
                    )
        if not queries and not sources:
            return None
        return {"queries": queries, "sources": sources}
