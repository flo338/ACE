from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Mapping, Sequence


from ace.credibility_estimation.logging import AgentLogger, RunLog
from ace.credibility_estimation.messages import (
    Message,
    Role,
    ToolCall,
    ToolResult,
    Usage,
)
from ace.credibility_estimation.pricing import ModelPricing
from ace.credibility_estimation.providers.base import LLMProvider, ProviderResponse
from ace.credibility_estimation.telemetry import Telemetry, ToolCallRecord
from ace.credibility_estimation.tools.base import Tool, ToolRegistry


DATE_NOTE = "Note: Today is the {today}."


def with_date_note(prompt: str, *, today: date | None = None) -> str:
    note = DATE_NOTE.format(today=(today or date.today()).isoformat())
    body = prompt.rstrip()
    return f"{body}\n\n{note}" if body else note


@dataclass(frozen=True)
class AgentResult:
    run_id: str
    final_text: str | None
    messages: tuple[Message, ...]
    usage: Usage
    iterations: int
    log_path: Path | None
    telemetry: Telemetry


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        system_prompt: str | None = None,
        tools: Sequence[Tool] | ToolRegistry = (),
        logger: AgentLogger | None = None,
        max_iterations: int = 8,
        pricing: ModelPricing | Mapping[str, ModelPricing] | None = None,
        date_note: bool = True,
    ) -> None:
        """``pricing`` may be a single :class:`ModelPricing` or a price table
        (``{model: ModelPricing}``, e.g. from
        :func:`~credibility_estimation.load_pricing`); for a table the row
        matching the provider's model is used, or cost is ``None`` if absent.
        ``date_note`` appends today's date to the opening prompt.
        """
        self.provider = provider
        self.system_prompt = system_prompt
        self.registry = (
            tools if isinstance(tools, ToolRegistry) else ToolRegistry(list(tools))
        )
        self.logger = logger
        self.max_iterations = max_iterations
        self.pricing = pricing
        self.date_note = date_note

    def _resolve_pricing(self) -> ModelPricing | None:
        if isinstance(self.pricing, Mapping):
            return self.pricing.get(self.provider.config.model)
        return self.pricing

    def _seed_message(self, user_input: str | Message) -> Message:
        if isinstance(user_input, Message):
            if self.date_note and user_input.role is Role.user and user_input.content:
                return replace(user_input, content=with_date_note(user_input.content))
            return user_input
        content = with_date_note(user_input) if self.date_note else user_input
        return Message(role=Role.user, content=content)

    async def run(
        self,
        user_input: str | Message,
        *,
        run_id: str | None = None,
        extra_messages: Sequence[Message] = (),
        semaphore: asyncio.Semaphore | None = None,
    ) -> AgentResult:
        if semaphore is not None:
            async with semaphore:
                return await self.run(
                    user_input,
                    run_id=run_id,
                    extra_messages=extra_messages,
                )
        seed: Message = self._seed_message(user_input)
        messages: list[Message] = [*extra_messages, seed]
        usage_total = Usage()
        tool_records: list[ToolCallRecord] = []
        llm_time_ms = 0.0
        llm_calls = 0
        finish_reason: str | None = None
        wall_start = time.perf_counter()

        run_log: RunLog | None = self.logger.open_run(run_id) if self.logger else None
        actual_run_id = run_log.run_id if run_log else (run_id or "no-log")
        log_path = run_log.path if run_log else None

        if run_log:
            run_log.run_start(prompt=seed.content, system=self.system_prompt)

        def build_telemetry(iterations: int) -> Telemetry:
            return Telemetry.build(
                run_id=actual_run_id,
                provider=self.provider.name,
                model=self.provider.config.model,
                iterations=iterations,
                finish_reason=finish_reason,
                usage=usage_total,
                wall_time_ms=(time.perf_counter() - wall_start) * 1000.0,
                llm_time_ms=llm_time_ms,
                llm_calls=llm_calls,
                tool_calls=tool_records,
                pricing=self._resolve_pricing(),
            )

        try:
            for iteration in range(1, self.max_iterations + 1):
                if run_log:
                    run_log.iteration_start(iteration=iteration)
                    run_log.request(
                        iteration=iteration,
                        provider=self.provider.name,
                        model=self.provider.config.model,
                        system=self.system_prompt,
                        messages=list(messages),
                        tools=self.registry.names(),
                    )

                call_start = time.perf_counter()
                response = await self.provider.generate(
                    messages,
                    tools=list(self.registry),
                    system=self.system_prompt,
                )
                latency_ms = (time.perf_counter() - call_start) * 1000.0
                llm_time_ms += latency_ms
                llm_calls += 1
                usage_total = usage_total + response.usage
                finish_reason = response.finish_reason

                if run_log:
                    run_log.response(
                        iteration=iteration,
                        response=response,
                        latency_ms=latency_ms,
                    )

                messages.append(self._assistant_message_from(response))

                if not response.tool_calls:
                    telemetry = build_telemetry(iteration)
                    if run_log:
                        run_log.finish(
                            iterations=iteration,
                            final_text=response.text,
                            usage=usage_total,
                        )
                        run_log.telemetry(telemetry=telemetry)
                    return AgentResult(
                        run_id=actual_run_id,
                        final_text=response.text,
                        messages=tuple(messages),
                        usage=usage_total,
                        iterations=iteration,
                        log_path=log_path,
                        telemetry=telemetry,
                    )

                tool_messages = await self._dispatch_tools(
                    response.tool_calls,
                    iteration=iteration,
                    run_log=run_log,
                    records=tool_records,
                )
                messages.extend(tool_messages)

            messages.append(
                Message(
                    role=Role.user,
                    content=(
                        "You have used up your tool-call budget. "
                        "You must now produce your final answer based on what you have gathered so far. "
                        "Do not request any further tool calls."
                    ),
                )
            )
            call_start = time.perf_counter()
            final_response = await self.provider.generate(
                messages,
                tools=[],
                system=self.system_prompt,
            )
            llm_time_ms += (time.perf_counter() - call_start) * 1000.0
            llm_calls += 1
            usage_total = usage_total + final_response.usage
            telemetry = build_telemetry(self.max_iterations)
            if run_log:
                run_log.finish(
                    iterations=self.max_iterations,
                    final_text=final_response.text,
                    usage=usage_total,
                )
                run_log.telemetry(telemetry=telemetry)
            messages.append(self._assistant_message_from(final_response))
            return AgentResult(
                run_id=actual_run_id,
                final_text=final_response.text,
                messages=tuple(messages),
                usage=usage_total,
                iterations=self.max_iterations,
                log_path=log_path,
                telemetry=telemetry,
            )
        finally:
            if run_log:
                run_log.close()

    async def _dispatch_tools(
        self,
        calls: Sequence[ToolCall],
        *,
        iteration: int,
        run_log: RunLog | None,
        records: list[ToolCallRecord],
    ) -> list[Message]:
        async def run_one(call: ToolCall) -> tuple[ToolCall, ToolResult, float]:
            if run_log:
                run_log.tool_call(iteration=iteration, call=call)
            try:
                tool = self.registry.get(call.name)
            except KeyError as exc:
                result = ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    content={"error": "unknown_tool", "detail": str(exc)},
                    is_error=True,
                )
                return call, result, 0.0
            start = time.perf_counter()
            raw_result = await tool.execute(call.args)
            duration_ms = (time.perf_counter() - start) * 1000.0
            result = replace(raw_result, tool_call_id=call.id)
            return call, result, duration_ms

        completed = await asyncio.gather(*(run_one(c) for c in calls))

        tool_messages: list[Message] = []
        for call, result, duration_ms in completed:
            records.append(
                ToolCallRecord(
                    iteration=iteration,
                    name=call.name,
                    args=dict(call.args),
                    duration_ms=duration_ms,
                    is_error=result.is_error,
                )
            )
            if run_log:
                run_log.tool_result(
                    iteration=iteration,
                    result=result,
                    duration_ms=duration_ms,
                )
            tool_messages.append(
                Message(
                    role=Role.tool,
                    content=self._stringify_tool_content(result.content),
                    tool_call_id=call.id,
                    name=call.name,
                )
            )
        return tool_messages

    @staticmethod
    def _assistant_message_from(response: ProviderResponse) -> Message:
        return Message(
            role=Role.assistant,
            content=response.text,
            tool_calls=response.tool_calls,
            raw_content=response.raw,
        )

    @staticmethod
    def _stringify_tool_content(content: object) -> str:
        if isinstance(content, str):
            return content
        import json as _json

        try:
            return _json.dumps(content, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(content)
