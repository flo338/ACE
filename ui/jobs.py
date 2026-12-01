from __future__ import annotations

import asyncio
import itertools
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from ace.credibility_estimation import (
    AgentLogger,
    ProviderConfig,
    Telemetry,
    build_provider,
)
from ace.credibility_estimation.methods.base import RatingMethod
from ace.credibility_estimation.methods.models import DimensionRating
from ace.credibility_estimation.methods.registry import build_method
from ace.db import database
from ace.env import REPO_ROOT
from ui.catalog import Target
from ui.forms import RateRequest

LOG_DIR = REPO_ROOT / "logs" / "ui"

logger = logging.getLogger("ui")


class Status(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True, kw_only=True)
class Outcome:
    method: str
    rating: DimensionRating
    telemetry: Telemetry
    rating_id: int | None


@dataclass(kw_only=True)
class TargetRun:
    target: Target
    status: Status = Status.QUEUED
    outcome: Outcome | None = None
    error: str | None = None
    duration_s: float | None = None


@dataclass(kw_only=True)
class Job:
    id: int
    request: RateRequest
    runs: list[TargetRun]
    created_at: datetime = field(default_factory=datetime.now)

    @property
    def finished(self) -> bool:
        return all(run.status in (Status.DONE, Status.FAILED) for run in self.runs)


class RatingRunner:
    def __init__(self, *, db_path: Path, log_dir: Path = LOG_DIR) -> None:
        self.db_path = db_path
        self.log_dir = log_dir
        self._write_lock = threading.Lock()

    async def rate(self, *, request: RateRequest, target: Target) -> Outcome:
        method = self.build_method(request=request, target=target)
        rating, telemetry = await method.run(request.source)
        rating_id = None
        if request.save:
            rating_id = await asyncio.to_thread(
                self.save, request=request, target=target, method=method, rating=rating
            )
        return Outcome(
            method=method.name, rating=rating, telemetry=telemetry, rating_id=rating_id
        )

    def build_method(self, *, request: RateRequest, target: Target) -> RatingMethod:
        provider = build_provider(
            name=request.preset.provider,
            config=ProviderConfig(
                model=request.preset.model, temperature=request.preset.temperature
            ),
        )
        regression = request.regressions.get(target.key)
        return build_method(
            name=request.family.methods[target.key],
            provider=provider,
            logger=AgentLogger(self.log_dir),
            model=str(regression) if regression else None,
        )

    def save(
        self,
        *,
        request: RateRequest,
        target: Target,
        method: RatingMethod,
        rating: DimensionRating,
    ) -> int:
        with self._write_lock:
            conn = database.connect(self.db_path)
            try:
                database.ensure_schema(conn)
                method_id = database.get_or_create_method(
                    conn,
                    name=method.name,
                    backbone=request.preset.model,
                    description=method.DESCRIPTION,
                )
                rating_id = target.table.store(
                    conn,
                    method_id=method_id,
                    fields=asdict(rating),
                    source_url=request.source,
                )
                conn.commit()
                return rating_id
            finally:
                conn.close()


class JobManager:
    """Jobs must be submitted from within the server's event loop, which runs their
    targets as background tasks.
    """

    def __init__(self, *, runner: RatingRunner) -> None:
        self.runner = runner
        self._jobs: dict[int, Job] = {}
        self._ids = itertools.count(start=1)
        # The loop keeps only weak references to its tasks.
        self._tasks: set[asyncio.Task] = set()

    def submit(self, request: RateRequest) -> Job:
        job = Job(
            id=next(self._ids),
            request=request,
            runs=[TargetRun(target=target) for target in request.targets],
        )
        self._jobs[job.id] = job
        for run in job.runs:
            task = asyncio.create_task(self._execute(request=request, run=run))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        return job

    def get(self, job_id: int) -> Job | None:
        return self._jobs.get(job_id)

    def all(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda job: job.id, reverse=True)

    async def _execute(self, *, request: RateRequest, run: TargetRun) -> None:
        run.status = Status.RUNNING
        started = time.monotonic()
        try:
            run.outcome = await self.runner.rate(request=request, target=run.target)
            run.status = Status.DONE
        except Exception as error:
            logger.exception("Rating %s on %s failed", request.source, run.target.key)
            run.error = f"{type(error).__name__}: {error}"
            run.status = Status.FAILED
        finally:
            run.duration_s = time.monotonic() - started
