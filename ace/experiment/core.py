from __future__ import annotations

import asyncio
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable, Sequence

from tqdm.auto import tqdm

from ace.credibility_estimation import FatalError, Telemetry, ToolStat, Usage
from ace.credibility_estimation.methods.models import (
    BiasRating,
    Credibility,
    FactualityRating,
    credibility_from_dict,
)

type Prediction = Credibility | FactualityRating | BiasRating
RunFn = Callable[[Any], Awaitable[tuple[Prediction, Telemetry]]]
ItemCallback = Callable[["ItemResult"], None]


@dataclass(frozen=True)
class ItemResult:
    index: int
    input: Any
    run_id: str | None
    telemetry: Telemetry | None
    error: str | None
    duration_ms: float
    credibility: Credibility | None = None
    factuality: FactualityRating | None = None
    bias: BiasRating | None = None

    @staticmethod
    def prediction_fields(prediction: Prediction) -> dict[str, Prediction]:
        if isinstance(prediction, FactualityRating):
            return {"factuality": prediction}
        if isinstance(prediction, BiasRating):
            return {"bias": prediction}
        return {"credibility": prediction}

    @classmethod
    def from_jsonable(cls, data: dict[str, Any]) -> ItemResult:
        telemetry, credibility = data.get("telemetry"), data.get("credibility")
        factuality, bias = data.get("factuality"), data.get("bias")
        return cls(
            index=data["index"],
            input=data["input"],
            run_id=data.get("run_id"),
            telemetry=Telemetry.from_jsonable(telemetry) if telemetry else None,
            error=data.get("error"),
            duration_ms=data["duration_ms"],
            credibility=credibility_from_dict(credibility) if credibility else None,
            factuality=FactualityRating.from_dict(factuality) if factuality else None,
            bias=BiasRating.from_dict(bias) if bias else None,
        )


@dataclass(frozen=True)
class ExperimentSummary:
    n_items: int
    n_ok: int
    n_error: int
    total_usage: Usage
    total_cost_usd: float | None
    total_llm_calls: int
    total_item_llm_time_ms: float
    wall_time_ms: float
    tool_stats: tuple[ToolStat, ...]


@dataclass(frozen=True)
class ExperimentResult:
    name: str
    experiment_id: str
    created_at: str
    git_sha: str | None
    config: dict[str, Any]
    summary: ExperimentSummary
    items: tuple[ItemResult, ...]

    def summary_line(self) -> str:
        s = self.summary
        cost = (
            f" | cost=${s.total_cost_usd:.4f}" if s.total_cost_usd is not None else ""
        )
        errors = f", {s.n_error} error(s)" if s.n_error else ""
        return (
            f"[{self.name}] {s.n_ok}/{s.n_items} ok{errors}{cost}"
            f" | tokens={s.total_usage.total_tokens}"
        )


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _merge_tool_stats(stat_groups: list[Sequence[ToolStat]]) -> tuple[ToolStat, ...]:
    counts: dict[str, int] = {}
    errors: dict[str, int] = {}
    durations: dict[str, float] = {}
    for stats in stat_groups:
        for s in stats:
            counts[s.name] = counts.get(s.name, 0) + s.count
            errors[s.name] = errors.get(s.name, 0) + s.errors
            durations[s.name] = durations.get(s.name, 0.0) + s.total_duration_ms
    return tuple(
        ToolStat(
            name=name,
            count=counts[name],
            errors=errors[name],
            total_duration_ms=durations[name],
        )
        for name in counts
    )


class Experiment:
    def __init__(
        self,
        name: str,
        fn: RunFn,
        inputs: Sequence[Any],
        *,
        config: dict[str, Any] | None = None,
        concurrency: int = 8,
        show_progress: bool = True,
        on_item: ItemCallback | None = None,
        done: Sequence[ItemResult] = (),
    ) -> None:
        self.name = name
        self.fn = fn
        self.inputs = list(inputs)
        self.config = dict(config) if config is not None else {}
        self.concurrency = max(1, concurrency)
        self.show_progress = show_progress
        self.on_item = on_item
        self.done = tuple(done)

    async def run(self) -> ExperimentResult:
        sem = asyncio.Semaphore(self.concurrency)
        wall_start = time.perf_counter()
        fatal: FatalError | None = None

        async def run_one(index: int, item: Any) -> ItemResult:
            nonlocal fatal
            async with sem:
                if fatal is not None:
                    raise fatal
                start = time.perf_counter()
                try:
                    prediction, telemetry = await self.fn(item)
                except FatalError as exc:
                    fatal = exc
                    raise
                except Exception as exc:  # noqa: BLE001
                    return ItemResult(
                        index=index,
                        input=item,
                        run_id=None,
                        telemetry=None,
                        error=f"{type(exc).__name__}: {exc}",
                        duration_ms=(time.perf_counter() - start) * 1000.0,
                    )
                return ItemResult(
                    index=index,
                    input=item,
                    run_id=telemetry.run_id,
                    telemetry=telemetry,
                    error=None,
                    duration_ms=(time.perf_counter() - start) * 1000.0,
                    **ItemResult.prediction_fields(prediction),
                )

        done = {item.index for item in self.done}
        tasks = [
            asyncio.create_task(run_one(i, x))
            for i, x in enumerate(self.inputs)
            if i not in done
        ]
        items: list[ItemResult] = list(self.done)
        pending = asyncio.as_completed(tasks)
        bar = None
        if self.show_progress:
            bar = tqdm(
                pending,
                total=len(self.inputs),
                initial=len(self.done),
                desc=self.name,
            )
            pending = bar

        running_cost = 0.0
        running_tokens = 0
        any_cost = False
        for item in self.done:
            if item.telemetry is not None:
                running_tokens += item.telemetry.usage.total_tokens
                if item.telemetry.cost_usd is not None:
                    running_cost += item.telemetry.cost_usd
                    any_cost = True
        try:
            for coro in pending:
                item = await coro
                items.append(item)
                if self.on_item is not None:
                    self.on_item(item)
                if bar is not None and item.telemetry is not None:
                    running_tokens += item.telemetry.usage.total_tokens
                    if item.telemetry.cost_usd is not None:
                        running_cost += item.telemetry.cost_usd
                        any_cost = True
                    postfix = {"tok": f"{running_tokens:,}"}
                    if any_cost:
                        postfix = {"cost": f"${running_cost:.4f}", **postfix}
                    bar.set_postfix(postfix)
        except FatalError:
            if bar is not None:
                bar.close()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        items.sort(key=lambda it: it.index)

        wall_ms = (time.perf_counter() - wall_start) * 1000.0
        return ExperimentResult(
            name=self.name,
            experiment_id=uuid.uuid4().hex,
            created_at=datetime.now(UTC).isoformat(),
            git_sha=_git_sha(),
            config=self.config,
            summary=self._summarize(items, wall_ms),
            items=tuple(items),
        )

    def _summarize(self, items: list[ItemResult], wall_ms: float) -> ExperimentSummary:
        ok = [it for it in items if it.error is None and it.telemetry is not None]
        total_usage = Usage()
        total_cost = 0.0
        any_cost = False
        total_llm_calls = 0
        total_llm_time = 0.0
        for it in ok:
            tel = it.telemetry
            assert tel is not None
            total_usage = total_usage + tel.usage
            if tel.cost_usd is not None:
                total_cost += tel.cost_usd
                any_cost = True
            total_llm_calls += tel.llm_calls
            total_llm_time += tel.llm_time_ms
        return ExperimentSummary(
            n_items=len(items),
            n_ok=len(ok),
            n_error=sum(1 for it in items if it.error is not None),
            total_usage=total_usage,
            total_cost_usd=total_cost if any_cost else None,
            total_llm_calls=total_llm_calls,
            total_item_llm_time_ms=total_llm_time,
            wall_time_ms=wall_ms,
            tool_stats=_merge_tool_stats([it.telemetry.tool_stats for it in ok]),
        )
