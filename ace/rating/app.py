from __future__ import annotations

import csv
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from ace.env import REPO_ROOT
from ace.credibility_estimation import (
    AgentLogger,
    ProviderConfig,
    ProviderName,
    build_provider,
)
from ace.credibility_estimation.methods.registry import MethodName, build_method
from ace.credibility_estimation.methods.models import BiasRating, FactualityRating
from ace.db import database
from ace.experiment import Experiment
from ace.socials import fathom, platform_for_domain

logger = logging.getLogger("estimations")


class ProviderCfg(BaseModel):
    """``temperature: null`` omits the parameter — required for models that reject
    sampling parameters (Claude Opus 4.7+ / Sonnet 5, OpenAI reasoning models).
    ``extra`` is forwarded verbatim to the SDK request (e.g. Anthropic
    ``thinking`` / ``output_config``, OpenAI ``reasoning``).
    """

    name: ProviderName = ProviderName.GEMINI
    model: str = "gemini-3-flash-preview"
    temperature: float | None = 0.1
    max_output_tokens: int | None = None
    # Retries of one failed request on transient errors (408/429/5xx).
    max_retries: int = 3
    extra: dict[str, Any] = Field(default_factory=dict)


class MethodCfg(BaseModel):
    impl: MethodName
    # Regression model under ``models/`` a multistage method combines its
    # ratings with (``scripts/train_factuality_model.py`` /
    # ``scripts/train_bias_model.py``).
    model: str | None = None


class EstimationCfg(BaseModel):
    name: str
    description: str = ""
    inputs: list[str] = Field(default_factory=list)
    inputs_csv: str | None = None
    csv_column: str | None = None
    concurrency: int = 4
    log_dir: str = "logs/ratings"
    db_path: str | None = None  # defaults to database.DB_PATH when unset


class Config(BaseModel):
    provider: ProviderCfg = Field(default_factory=ProviderCfg)
    method: MethodCfg
    estimation: EstimationCfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)


@dataclass(frozen=True)
class StoredRating:
    source: str
    source_pk: int
    rating_id: int
    source_name: str | None
    credibility: float | None
    factual_reporting: float | None
    bias: float | None
    country: str | None


@dataclass(frozen=True)
class EstimationResult:
    name: str
    method_id: int
    db_path: str
    stored: tuple[StoredRating, ...]
    skipped: tuple[str, ...]
    errors: tuple[tuple[str, str], ...]


def already_rated_domains(conn, method_id: int) -> set[str]:
    rows = conn.execute(
        "SELECT DISTINCT s.domain FROM sources s "
        "JOIN ratings r ON r.source_pk = s.id "
        "WHERE s.domain IS NOT NULL AND r.method_id = ?",
        (method_id,),
    )
    return {row[0] for row in rows}


def store_factuality_rating(
    conn,
    *,
    method_id: int,
    source: str,
    rating: FactualityRating,
) -> StoredRating:
    rating_id = database.store_factuality_rating(
        conn, source_url=source, method_id=method_id, fields=asdict(rating)
    )
    conn.commit()
    return StoredRating(
        source=source,
        source_pk=database.get_source_by_url(conn, source),
        rating_id=rating_id,
        source_name=rating.name,
        credibility=None,
        factual_reporting=rating.factuality_score,
        bias=None,
        country=rating.country,
    )


def store_bias_rating(
    conn,
    *,
    method_id: int,
    source: str,
    rating: BiasRating,
) -> StoredRating:
    rating_id = database.store_bias_rating(
        conn, source_url=source, method_id=method_id, fields=asdict(rating)
    )
    conn.commit()
    return StoredRating(
        source=source,
        source_pk=database.get_source_by_url(conn, source),
        rating_id=rating_id,
        source_name=None,
        credibility=None,
        factual_reporting=None,
        bias=rating.bias_score,
        country=None,
    )


def load_urls(cfg: Config) -> list[str]:
    if cfg.estimation.inputs_csv:
        col = cfg.estimation.csv_column or "source_url"
        with Path(cfg.estimation.inputs_csv).open(encoding="utf-8") as f:
            return [
                row[col].strip()
                for row in csv.DictReader(f)
                if row.get(col, "").strip()
            ]
    return [s.strip() for s in cfg.estimation.inputs if s.strip()]


async def run_estimation(cfg: Config) -> EstimationResult:
    db_path = (
        Path(cfg.estimation.db_path) if cfg.estimation.db_path else database.DB_PATH
    )
    conn = database.connect(db_path)
    try:
        created = database.ensure_schema(conn)
        if created:
            logger.info("created missing tables: %s", ", ".join(created))

        provider = build_provider(
            name=cfg.provider.name,
            config=ProviderConfig(
                model=cfg.provider.model,
                temperature=cfg.provider.temperature,
                max_output_tokens=cfg.provider.max_output_tokens,
                max_retries=cfg.provider.max_retries,
                extra=cfg.provider.extra,
            ),
        )
        logger_ = AgentLogger(REPO_ROOT / cfg.estimation.log_dir)
        method = build_method(
            name=cfg.method.impl,
            provider=provider,
            logger=logger_,
            model=cfg.method.model,
        )

        method_id = database.get_or_create_method(
            conn,
            name=method.name,
            backbone=cfg.provider.model,
            description=method.DESCRIPTION,
        )
        conn.commit()
        logger.info("method %r -> method_id=%s", method.name, method_id)

        urls = load_urls(cfg)

        rated = already_rated_domains(conn, method_id=method_id)
        to_run: list[str] = []
        skipped: list[str] = []
        seen: set[str] = set()
        for source in urls:
            source = source.strip()
            if not source:
                continue
            domain = fathom(source).registered_domain.lower() or None
            platform = platform_for_domain(domain) if domain else None
            if platform is not None:
                skipped.append(source)
                logger.info("skip %s — social-media (%s)", source, platform)
                continue
            if domain is not None and (domain in rated or domain in seen):
                skipped.append(source)
                logger.info("skip %s — domain %r already rated", source, domain)
                continue
            if domain is not None:
                seen.add(domain)
            to_run.append(source)

        logger.info(
            "estimating %d source(s) (%d skipped) with model %r",
            len(to_run),
            len(skipped),
            cfg.provider.model,
        )

        stored: list[StoredRating] = []

        async def fn(url: str) -> Any:
            prediction, telemetry = await method.run(url)
            if isinstance(prediction, FactualityRating):
                record = store_factuality_rating(
                    conn, method_id=method_id, source=url, rating=prediction
                )
            else:
                record = store_bias_rating(
                    conn, method_id=method_id, source=url, rating=prediction
                )
            stored.append(record)
            logger.info(
                "stored %s -> source_pk=%s rating_id=%s "
                "(name=%s, cred=%s, fact=%s, bias=%s, country=%s)",
                url,
                record.source_pk,
                record.rating_id,
                record.source_name,
                record.credibility,
                record.factual_reporting,
                record.bias,
                record.country,
            )
            return prediction, telemetry

        batch = Experiment(
            name=cfg.estimation.name,
            fn=fn,
            inputs=to_run,
            config=cfg.model_dump(),
            concurrency=cfg.estimation.concurrency,
        )
        result = await batch.run()

        errors: list[tuple[str, str]] = []
        for item in result.items:
            if item.error is not None:
                source = str(item.input).strip()
                logger.warning("error %s — agent error: %s", source, item.error)
                errors.append((source, item.error))

        logger.info(
            "done: %d stored, %d skipped, %d error(s)",
            len(stored),
            len(skipped),
            len(errors),
        )
        return EstimationResult(
            name=cfg.estimation.name,
            method_id=method_id,
            db_path=str(db_path),
            stored=tuple(stored),
            skipped=tuple(skipped),
            errors=tuple(errors),
        )
    finally:
        conn.close()
