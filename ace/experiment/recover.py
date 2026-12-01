from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Self

from ace.credibility_estimation.agent import DATE_NOTE, Agent, AgentResult
from ace.credibility_estimation.logging import read_log
from ace.credibility_estimation.messages import Message
from ace.credibility_estimation.methods.base import Method
from ace.credibility_estimation.providers.base import (
    LLMProvider,
    ProviderConfig,
    ProviderResponse,
)
from ace.credibility_estimation.telemetry import Telemetry
from ace.env import REPO_ROOT
from ace.experiment.app import Config, build_configured_method, load_rows
from ace.experiment.core import ItemResult
from ace.experiment.serialize import IncrementalSaver

RUN_DIR_FORMAT = "%Y-%m-%d_%H-%M-%S"
DATE_NOTE_SUFFIX = re.compile(
    r"\n\n"
    + re.escape(DATE_NOTE).replace(re.escape("{today}"), r"\d{4}-\d{2}-\d{2}")
    + r"\Z"
)


class NotRecorded(Exception):
    ...


@dataclass(frozen=True)
class RecordedAttempt:
    path: Path
    started: datetime
    finished: datetime | None
    final_text: str | None
    telemetry: Telemetry | None

    @classmethod
    def from_records(
        cls, path: Path, records: Sequence[dict[str, Any]]
    ) -> RecordedAttempt:
        finish = next((r for r in records if r["event"] == "finish"), None)
        telemetry = next((r for r in records if r["event"] == "telemetry"), None)
        return cls(
            path=path,
            started=datetime.fromisoformat(records[0]["ts"]),
            finished=datetime.fromisoformat(telemetry["ts"]) if telemetry else None,
            final_text=finish["final_text"] if finish else None,
            telemetry=Telemetry.from_jsonable(telemetry["telemetry"])
            if telemetry
            else None,
        )

    def result(self) -> AgentResult:
        if self.telemetry is None:
            raise NotRecorded(f"{self.path.name} never finished")
        return AgentResult(
            run_id=self.telemetry.run_id,
            final_text=self.final_text,
            messages=(),
            usage=self.telemetry.usage,
            iterations=self.telemetry.iterations,
            log_path=self.path,
            telemetry=self.telemetry,
        )


class AgentRunArchive:
    def __init__(
        self, attempts: Sequence[tuple[tuple[str | None, str], RecordedAttempt]]
    ) -> None:
        self._attempts: dict[tuple[str | None, str], list[RecordedAttempt]] = {}
        for key, attempt in sorted(attempts, key=lambda pair: pair[1].started):
            self._attempts.setdefault(key, []).append(attempt)
        self._cursors: dict[tuple[str | None, str], int] = {}

    def __len__(self) -> int:
        return sum(len(attempts) for attempts in self._attempts.values())

    @classmethod
    def from_logs(
        cls,
        log_dir: Path,
        model: str,
        start: datetime,
        end: datetime | None = None,
    ) -> AgentRunArchive:
        first_day = (start - timedelta(days=1)).date().isoformat()
        last_day = (end + timedelta(days=1)).date().isoformat() if end else None
        attempts = []
        for day in sorted(log_dir.iterdir()):
            if not day.is_dir() or day.name < first_day:
                continue
            if last_day is not None and day.name > last_day:
                continue
            for path in day.glob("*.jsonl"):
                records = read_log(path)
                if not records or records[0]["event"] != "run_start":
                    continue
                started = datetime.fromisoformat(records[0]["ts"])
                if started < start or (end is not None and started >= end):
                    continue
                request = next((r for r in records if r["event"] == "request"), None)
                if request is None or request["model"] != model:
                    continue
                prompt = DATE_NOTE_SUFFIX.sub("", records[0]["prompt"] or "")
                attempts.append(
                    (
                        (records[0]["system"], prompt),
                        RecordedAttempt.from_records(path=path, records=records),
                    )
                )
        return cls(attempts=attempts)

    def next(self, system: str | None, prompt: str) -> RecordedAttempt:
        key = (system, prompt.rstrip())
        attempts = self._attempts.get(key, [])
        cursor = self._cursors.get(key, 0)
        if cursor >= len(attempts):
            raise NotRecorded(f"no logged run left for {prompt[:80]!r}")
        self._cursors[key] = cursor + 1
        return attempts[cursor]


@dataclass
class AgentReplay:
    archive: AgentRunArchive
    consumed: list[RecordedAttempt] = field(default_factory=list)
    missed: bool = False

    def begin_item(self) -> None:
        self.consumed = []
        self.missed = False

    async def run(
        self, agent: Agent, user_input: str | Message, **_: Any
    ) -> AgentResult:
        prompt = user_input.content if isinstance(user_input, Message) else user_input
        try:
            attempt = self.archive.next(system=agent.system_prompt, prompt=prompt or "")
            self.consumed.append(attempt)
            return attempt.result()
        except NotRecorded:
            self.missed = True
            raise

    def __enter__(self) -> Self:
        self._original = Agent.run
        replay = self

        async def run(
            agent: Agent, user_input: str | Message, **kwargs: Any
        ) -> AgentResult:
            return await replay.run(agent, user_input, **kwargs)

        Agent.run = run
        return self

    def __exit__(self, *_: object) -> None:
        Agent.run = self._original


class ReplayProvider(LLMProvider):
    name = "replay"

    async def generate(
        self,
        messages: Sequence[Any],
        *,
        tools: Sequence[Any] = (),
        system: str | None = None,
    ) -> ProviderResponse:
        raise RuntimeError("recovery replays logged runs and never calls a model")


@dataclass(frozen=True)
class RecoveredItem:
    item: ItemResult
    finished: datetime


class RunRecovery:
    def __init__(self, cfg: Config, run_dir: Path, log_dir: Path | None = None) -> None:
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.log_dir = log_dir or REPO_ROOT / cfg.experiment.log_dir

    def window(self) -> tuple[datetime, datetime | None]:
        starts = sorted(
            datetime.strptime(sibling.name, RUN_DIR_FORMAT).astimezone()
            for sibling in self.run_dir.parent.iterdir()
            if sibling.is_dir()
        )
        start = datetime.strptime(self.run_dir.name, RUN_DIR_FORMAT).astimezone()
        later = [other for other in starts if other > start]
        return start, later[0] if later else None

    async def recover(self, archive: AgentRunArchive) -> list[RecoveredItem]:
        method: Method = build_configured_method(
            cfg=self.cfg,
            provider=ReplayProvider(
                config=ProviderConfig(model=self.cfg.provider.model)
            ),
            logger=None,
        )
        column = self.cfg.experiment.csv_column
        recovered: list[RecoveredItem] = []
        with AgentReplay(archive=archive) as replay:
            for index, row in enumerate(load_rows(self.cfg)):
                replay.begin_item()
                prediction, telemetry, error = None, None, None
                try:
                    prediction, telemetry = await method.run(str(row[column]).strip())
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"
                if replay.missed or not replay.consumed:
                    continue
                started = min(attempt.started for attempt in replay.consumed)
                finished = max(attempt.finished for attempt in replay.consumed)
                recovered.append(
                    RecoveredItem(
                        item=ItemResult(
                            index=index,
                            input=row,
                            run_id=telemetry.run_id if telemetry else None,
                            telemetry=telemetry,
                            error=error,
                            duration_ms=(finished - started).total_seconds() * 1000.0,
                            **(
                                ItemResult.prediction_fields(prediction)
                                if prediction is not None
                                else {}
                            ),
                        ),
                        finished=finished,
                    )
                )
        return sorted(recovered, key=lambda recovered_item: recovered_item.finished)

    def save(self, recovered: Sequence[RecoveredItem]) -> None:
        for name in ("results.csv", "items.jsonl", "experiment.json"):
            if (self.run_dir / name).exists():
                raise FileExistsError(f"{self.run_dir / name} exists; not overwriting")
        saver = IncrementalSaver(
            out_dir=self.run_dir,
            key_column=self.cfg.experiment.csv_column,
            config=self.cfg.model_dump(mode="json"),
        )
        for recovered_item in recovered:
            saver.add(recovered_item.item)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild a cancelled run's results.csv and items.jsonl from its agent logs."
    )
    parser.add_argument("run_dir", type=Path, help="The run directory to recover.")
    parser.add_argument(
        "--config",
        type=Path,
        help="The run's config; defaults to <run_dir>/config.yaml.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be recovered, write nothing.",
    )
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config or args.run_dir / "config.yaml")
    if cfg.experiment.name != args.run_dir.parent.name:
        parser.error(
            f"config is for {cfg.experiment.name!r}, run directory for "
            f"{args.run_dir.parent.name!r}"
        )
    recovery = RunRecovery(cfg=cfg, run_dir=args.run_dir)
    start, end = recovery.window()
    archive = AgentRunArchive.from_logs(
        log_dir=recovery.log_dir, model=cfg.provider.model, start=start, end=end
    )
    recovered = asyncio.run(recovery.recover(archive=archive))
    errors = sum(1 for recovered_item in recovered if recovered_item.item.error)
    print(
        json.dumps(
            {
                "logged_agent_runs": len(archive),
                "recovered_items": len(recovered),
                "of_which_errors": errors,
                "inputs": len(load_rows(cfg)),
            }
        )
    )
    if not args.dry_run:
        recovery.save(recovered=recovered)
        print(f"written to {args.run_dir}")


if __name__ == "__main__":
    main()
