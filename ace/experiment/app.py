from __future__ import annotations

import csv
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ace.env import REPO_ROOT
from ace.credibility_estimation import (
    AgentLogger,
    FatalError,
    ProviderConfig,
    ProviderName,
    build_provider,
)
from ace.credibility_estimation.methods.multistage.confidence import (
    use as use_confidence_scale,
)
from ace.credibility_estimation.methods.base import Method
from ace.credibility_estimation.methods.registry import MethodName, build_method
from ace.credibility_estimation.providers.base import LLMProvider
from ace.experiment import (
    Experiment,
    ExperimentResult,
    IncrementalSaver,
    new_run_dir,
    save_experiment,
)
from ace.experiment.capture import OutputCapture


RUNS_DIR = REPO_ROOT / "experiments" / "runs"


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
    model_config = ConfigDict(extra="forbid")

    impl: MethodName
    # Overrides the confidence scale every sub-agent reports on, e.g. ``"unit"``
    # to ask for a number instead of named levels. ``None`` leaves each stage on
    # the scale its own prompt is written for. See
    # :mod:`ace.credibility_estimation.methods.multistage.confidence`.
    confidence_scale: str | None = None
    # Tool-call budget of every agent the method runs (each sub-agent of a
    # multistage method); ``None`` keeps each agent's own (10 for most).
    max_iterations: int | None = Field(default=None, ge=1)
    # Regression model under ``models/`` a multistage method combines its
    # ratings with (``scripts/train_factuality_model.py`` /
    # ``scripts/train_bias_model.py``).
    model: str | None = None


class ExperimentCfg(BaseModel):
    name: str
    description: str = ""
    inputs: list[str] = Field(default_factory=list)
    inputs_csv: str | None = None
    csv_column: str = "source_url"
    concurrency: int = 4
    log_dir: str = "logs/experiments"
    # Mirror the run's stdout/stderr into ``<run_dir>/logs/``; see
    # :class:`ace.experiment.capture.OutputCapture`.
    capture_output: bool = True


class Config(BaseModel):
    provider: ProviderCfg = Field(default_factory=ProviderCfg)
    method: MethodCfg
    experiment: ExperimentCfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)


def resolve_path(path: str | Path) -> Path:
    candidates = [Path(path), REPO_ROOT / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not locate {str(path)!r}; tried: "
        + ", ".join(str(c) for c in candidates)
    )


def load_rows(cfg: Config) -> list[dict[str, str]]:
    column = cfg.experiment.csv_column
    if cfg.experiment.inputs_csv:
        with resolve_path(path=cfg.experiment.inputs_csv).open(
            encoding="utf-8-sig"
        ) as handle:
            return [
                row for row in csv.DictReader(handle) if (row.get(column) or "").strip()
            ]
    return [{column: url.strip()} for url in cfg.experiment.inputs if url.strip()]


async def run_experiment(
    cfg: Config,
    *,
    output_dir: str | Path | None = None,
    resume: bool = False,
    limit: int | None = None,
) -> ExperimentResult:
    if resume:
        if output_dir is None:
            raise ValueError("resume needs the output_dir of the run to continue")
        _check_resumable(cfg=cfg, run_dir=Path(output_dir))
    out = (
        Path(output_dir)
        if output_dir
        else new_run_dir(base_dir=RUNS_DIR, name=cfg.experiment.name)
    )
    out.mkdir(parents=True, exist_ok=True)
    capture = (
        OutputCapture(log_dir=out / "logs")
        if cfg.experiment.capture_output
        else nullcontext()
    )
    with capture:
        return await _run(cfg=cfg, out=out, resume=resume, limit=limit)


RESUMABLE_METHOD_CHANGES = ("max_iterations",)


def _check_resumable(cfg: Config, run_dir: Path) -> None:
    saved = Config.model_validate(
        yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    ).model_dump(mode="json")
    current = cfg.model_dump(mode="json")
    for key in RESUMABLE_METHOD_CHANGES:
        before, after = saved["method"].pop(key), current["method"].pop(key)
        if before != after:
            print(f"resuming with method.{key}={after} (was {before})")
    differing = [
        key for key in ("provider", "method") if saved.get(key) != current[key]
    ] + [
        f"experiment.{key}"
        for key in ("inputs", "inputs_csv", "csv_column")
        if saved["experiment"].get(key) != current["experiment"][key]
    ]
    if differing:
        raise ValueError(
            f"cannot resume {run_dir}: {', '.join(differing)} differ from its config.yaml"
        )


async def _run(
    cfg: Config, out: Path, resume: bool, limit: int | None = None
) -> ExperimentResult:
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
    method = build_configured_method(
        cfg=cfg,
        provider=provider,
        logger=AgentLogger(REPO_ROOT / cfg.experiment.log_dir),
    )

    rows = load_rows(cfg)[:limit]
    column = cfg.experiment.csv_column

    async def fn(row: dict[str, str]) -> Any:
        return await method.run(str(row[column]).strip())

    config = cfg.model_dump(mode="json")
    if resume:
        saver = IncrementalSaver.resume(
            out_dir=out, inputs=rows, key_column=column, config=config
        )
        print(f"resuming {out}: {len(saver.items)}/{len(rows)} items already done")
    else:
        saver = IncrementalSaver(out_dir=out, key_column=column, config=config)
    experiment = Experiment(
        name=cfg.experiment.name,
        fn=fn,
        inputs=rows,
        config=config,
        concurrency=cfg.experiment.concurrency,
        on_item=saver.add,
        done=saver.items,
    )
    try:
        result = await experiment.run()
    except FatalError as exc:
        print(
            f"[{cfg.experiment.name}] stopped: {exc} | {len(saver.items)}/{len(rows)}"
            f" items done; continue with --resume {out}"
        )
        raise

    save_experiment(result, out, key_column=column)
    print(f"{result.summary_line()} | {out}")
    return result


def build_configured_method(
    cfg: Config, provider: LLMProvider, logger: AgentLogger | None
) -> Method:
    if cfg.method.confidence_scale is not None:
        use_confidence_scale(cfg.method.confidence_scale)
    return build_method(
        name=cfg.method.impl,
        provider=provider,
        logger=logger,
        max_iterations=cfg.method.max_iterations,
        model=cfg.method.model,
    )
