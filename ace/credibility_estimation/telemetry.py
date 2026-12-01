from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

from ace.credibility_estimation.messages import Usage
from ace.credibility_estimation.pricing import ModelPricing


@dataclass(frozen=True)
class ToolCallRecord:
    iteration: int
    name: str
    args: dict[str, Any]
    duration_ms: float
    is_error: bool


@dataclass(frozen=True)
class ToolStat:
    name: str
    count: int
    errors: int
    total_duration_ms: float


@dataclass(frozen=True)
class Telemetry:
    run_id: str
    provider: str
    model: str
    iterations: int
    finish_reason: str | None
    usage: Usage
    cost_usd: float | None
    wall_time_ms: float
    llm_time_ms: float
    tool_time_ms: float
    llm_calls: int
    tool_stats: tuple[ToolStat, ...]
    tool_calls: tuple[ToolCallRecord, ...]

    @classmethod
    def build(
        cls,
        *,
        run_id: str,
        provider: str,
        model: str,
        iterations: int,
        finish_reason: str | None,
        usage: Usage,
        wall_time_ms: float,
        llm_time_ms: float,
        llm_calls: int,
        tool_calls: Sequence[ToolCallRecord],
        pricing: ModelPricing | None,
    ) -> Telemetry:
        counts: dict[str, int] = defaultdict(int)
        errors: dict[str, int] = defaultdict(int)
        durations: dict[str, float] = defaultdict(float)
        for rec in tool_calls:
            counts[rec.name] += 1
            errors[rec.name] += int(rec.is_error)
            durations[rec.name] += rec.duration_ms
        tool_stats = tuple(
            ToolStat(
                name=name,
                count=counts[name],
                errors=errors[name],
                total_duration_ms=durations[name],
            )
            for name in counts
        )
        tool_time_ms = sum(rec.duration_ms for rec in tool_calls)
        return cls(
            run_id=run_id,
            provider=provider,
            model=model,
            iterations=iterations,
            finish_reason=finish_reason,
            usage=usage,
            cost_usd=pricing.cost(usage) if pricing is not None else None,
            wall_time_ms=wall_time_ms,
            llm_time_ms=llm_time_ms,
            tool_time_ms=tool_time_ms,
            llm_calls=llm_calls,
            tool_stats=tool_stats,
            tool_calls=tuple(tool_calls),
        )

    @classmethod
    def merge(cls, records: Sequence[Telemetry]) -> Telemetry:
        """Roll several agent runs into one rollup (e.g. a pipeline's sub-agents).

        Additive fields are summed; ``run_id``/``provider``/``model`` and
        ``finish_reason`` are taken from the first record. ``merge([t]) == t``.
        """
        if not records:
            raise ValueError("Telemetry.merge() needs at least one record")
        if len(records) == 1:
            return records[0]

        head = records[0]
        usage = Usage()
        cost = 0.0
        any_cost = False
        tool_calls: list[ToolCallRecord] = []
        for t in records:
            usage = usage + t.usage
            if t.cost_usd is not None:
                cost += t.cost_usd
                any_cost = True
            tool_calls.extend(t.tool_calls)

        counts: dict[str, int] = defaultdict(int)
        errors: dict[str, int] = defaultdict(int)
        durations: dict[str, float] = defaultdict(float)
        for t in records:
            for s in t.tool_stats:
                counts[s.name] += s.count
                errors[s.name] += s.errors
                durations[s.name] += s.total_duration_ms
        tool_stats = tuple(
            ToolStat(
                name=name,
                count=counts[name],
                errors=errors[name],
                total_duration_ms=durations[name],
            )
            for name in counts
        )

        return cls(
            run_id=head.run_id,
            provider=head.provider,
            model=head.model,
            iterations=sum(t.iterations for t in records),
            finish_reason=head.finish_reason,
            usage=usage,
            cost_usd=cost if any_cost else None,
            wall_time_ms=sum(t.wall_time_ms for t in records),
            llm_time_ms=sum(t.llm_time_ms for t in records),
            tool_time_ms=sum(t.tool_time_ms for t in records),
            llm_calls=sum(t.llm_calls for t in records),
            tool_stats=tool_stats,
            tool_calls=tuple(tool_calls),
        )

    @classmethod
    def from_jsonable(cls, data: dict[str, Any]) -> Telemetry:
        return cls(
            **{
                **data,
                "usage": Usage(**data["usage"]),
                "tool_stats": tuple(ToolStat(**stat) for stat in data["tool_stats"]),
                "tool_calls": tuple(
                    ToolCallRecord(**call) for call in data["tool_calls"]
                ),
            }
        )
