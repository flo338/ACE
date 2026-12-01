"""Compare experiment factuality/bias predictions against ground truth.

The foundation is :class:`Evaluator`, which scores a list of predicted
:class:`~ace.credibility_estimation.methods.models.Credibility` objects against
ground-truth lists, split per dimension into :meth:`Evaluator.evaluate_factuality`
and :meth:`Evaluator.evaluate_bias`. Everything else in this module only builds
those lists (from a run's ``results.csv``) or renders the result.

Input
-----
The experiment writes a self-contained ``results.csv`` holding each source, the
ground-truth columns carried over from its inputs CSV, and the method's
full-scale predictions. That file is the only input this module needs.

Scales
------
Predictions are always full scale (factuality ``0..10``, bias ``-10..10``).
Ground truth is either ``nominal`` — a label, which *is* the reduced scale (an
ordinal bin index) — or ``numeric``, i.e. already full scale.

Everything is scored on the reduced scale: predictions (and numeric truth) are
binned first, then compared. Accuracy, MSE and MAE are all reported per binning,
with the errors in bin units of that binning — so nominal ground truth never
needs invented full-scale midpoints.

Nominal truth the Scaler cannot place — bias "Questionable" and
"Conspiracy-Pseudoscience" carry no left-right position — is dropped from every
metric. Those sources do have a published ``bias_score`` that positions them, so
``—numeric-truth-fallback`` bins that column instead of discarding the row. Off
by default, since it changes how many sources a run is scored on.

Usage
-----
    poetry run python -m ace.experiment.evaluate \
        experiments/runs/multi_stage_factuality_haiku_6bin_510/<timestamp> \
        --gt-kind nominal

    # several runs pooled into one combined evaluation
    poetry run python -m ace.experiment.evaluate <results.csv> <run_dir> ... \
        --gt-kind nominal
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

from ace.credibility_estimation.methods.models import (
    Bias,
    Bias3Bin,
    Bias5Bin,
    Bias7Bin,
    Credibility,
    Factuality,
    Factuality3Bin,
    Factuality6Bin,
)
from ace.experiment.serialize import (
    BIAS_COLUMNS,
    BIAS_RATING_COLUMNS,
    FACTUALITY_COLUMNS,
    FACTUALITY_RATING_COLUMNS,
    SUB_DIMENSION_COLUMNS_BY_NAME,
    SubDimensionColumns,
)
from ace.scoring import Scaler, Scorer
from ace.scoring.types import Binning, TargetType

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RUNS_DIR = REPO_ROOT / "experiments" / "runs"

GroundTruthKind = Literal["nominal", "numeric"]

UNMAPPED = 0.0


@dataclass(frozen=True)
class DimensionConfig:
    name: str
    target_type: TargetType
    nominal_column: str
    numeric_column: str
    nominal_binnings: tuple[Binning, ...]
    numeric_binnings: tuple[Binning, ...]
    levels: Mapping[Binning, type[StrEnum]]
    full_scale_range: tuple[float, float]

    def binnings(self, kind: GroundTruthKind) -> tuple[Binning, ...]:
        return self.nominal_binnings if kind == "nominal" else self.numeric_binnings

    def finest_binning(self, kind: GroundTruthKind) -> Binning:
        return self.binnings(kind=kind)[0]

    def column(self, kind: GroundTruthKind) -> str:
        return self.nominal_column if kind == "nominal" else self.numeric_column

    def labels(self, binning: Binning) -> list[str]:
        return [level.value for level in self.levels[binning]]

    def label_at(self, binning: Binning, reduced: float | None) -> str:
        if reduced is None or reduced == UNMAPPED:
            return ""
        return self.labels(binning=binning)[int(reduced) - 1]

    def score_of(self, credibility: Credibility) -> float | None:
        return getattr(credibility, self.name).score

    def clamp(self, score: float) -> float:
        low, high = self.full_scale_range
        return min(max(score, low), high)


FACTUALITY = DimensionConfig(
    name="factuality",
    target_type="Factuality",
    nominal_column="factual_reporting",
    numeric_column="factual_reporting_score",
    nominal_binnings=("6bin", "3bin"),
    numeric_binnings=("6bin", "3bin"),
    levels={"3bin": Factuality3Bin, "6bin": Factuality6Bin},
    full_scale_range=(0.0, 10.0),
)

BIAS = DimensionConfig(
    name="bias",
    target_type="Bias",
    nominal_column="bias",
    numeric_column="bias_score",
    nominal_binnings=("5bin", "3bin"),
    numeric_binnings=("7bin", "5bin", "3bin"),
    levels={"3bin": Bias3Bin, "5bin": Bias5Bin, "7bin": Bias7Bin},
    full_scale_range=(-10.0, 10.0),
)

DIMENSIONS = (FACTUALITY, BIAS)


@dataclass(frozen=True)
class DimensionEval:
    source: str
    predicted_score: float | None
    predicted_reduced: float | None
    predicted_label: str
    truth_score: float | None
    truth_reduced: float
    truth_label: str
    correct: bool | None
    unmapped: bool


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class Evaluator:
    def __init__(
        self,
        scaler: Scaler | None = None,
        scorer: Scorer | None = None,
        numeric_truth_fallback: bool = False,
    ):
        self.scaler = scaler or Scaler()
        self.scorer = scorer or Scorer()
        self.numeric_truth_fallback = numeric_truth_fallback

    def evaluate_factuality(
        self,
        ground_truth: Sequence[Any],
        predictions: Sequence[Credibility],
        kind: GroundTruthKind,
        sources: Sequence[str] | None = None,
        binning: Binning | None = None,
        truth_scores: Sequence[Any] | None = None,
    ) -> list[DimensionEval]:
        return self._evaluate_dimension(
            dimension=FACTUALITY,
            ground_truth=ground_truth,
            predictions=predictions,
            kind=kind,
            sources=sources,
            binning=binning or FACTUALITY.finest_binning(kind=kind),
            truth_scores=truth_scores,
        )

    def evaluate_bias(
        self,
        ground_truth: Sequence[Any],
        predictions: Sequence[Credibility],
        kind: GroundTruthKind,
        sources: Sequence[str] | None = None,
        binning: Binning | None = None,
        truth_scores: Sequence[Any] | None = None,
    ) -> list[DimensionEval]:
        return self._evaluate_dimension(
            dimension=BIAS,
            ground_truth=ground_truth,
            predictions=predictions,
            kind=kind,
            sources=sources,
            binning=binning or BIAS.finest_binning(kind=kind),
            truth_scores=truth_scores,
        )

    def evaluate(
        self,
        factuality_ground_truth: Sequence[Any],
        bias_ground_truth: Sequence[Any],
        predictions: Sequence[Credibility],
        kind: GroundTruthKind,
        sources: Sequence[str] | None = None,
        meta: Mapping[str, Any] | None = None,
        factuality_truth_scores: Sequence[Any] | None = None,
        bias_truth_scores: Sequence[Any] | None = None,
    ) -> EvaluationResult:
        if (
            not len(factuality_ground_truth)
            == len(bias_ground_truth)
            == len(predictions)
        ):
            raise ValueError(
                "Ground truth lists and predictions must have the same length."
            )
        keys = self._sources(sources=sources, count=len(predictions))

        truths: dict[str, Sequence[Any]] = {
            FACTUALITY.name: factuality_ground_truth,
            BIAS.name: bias_ground_truth,
        }
        truth_scores: dict[str, Sequence[Any] | None] = {
            FACTUALITY.name: factuality_truth_scores,
            BIAS.name: bias_truth_scores,
        }
        score_dimension = {
            FACTUALITY.name: self.evaluate_factuality,
            BIAS.name: self.evaluate_bias,
        }
        evaluations: dict[str, dict[Binning, list[DimensionEval]]] = {
            dimension.name: {
                binning: score_dimension[dimension.name](
                    ground_truth=truths[dimension.name],
                    predictions=predictions,
                    kind=kind,
                    sources=keys,
                    binning=binning,
                    truth_scores=truth_scores[dimension.name],
                )
                for binning in dimension.binnings(kind=kind)
            }
            for dimension in DIMENSIONS
        }

        return EvaluationResult(
            kind=kind,
            sources=list(keys),
            sub_dimensions={
                dimension.name: SubDimensionTable.of(
                    dimension=dimension, predictions=predictions
                )
                for dimension in DIMENSIONS
            },
            evaluations=evaluations,
            metrics={
                dimension.name: self._metrics(
                    dimension=dimension,
                    by_binning=evaluations[dimension.name],
                    kind=kind,
                )
                for dimension in DIMENSIONS
            },
            confusions={
                dimension.name: {
                    binning: self._confusion(
                        dimension=dimension, evaluations=evals, binning=binning
                    )
                    for binning, evals in evaluations[dimension.name].items()
                }
                for dimension in DIMENSIONS
            },
            meta=dict(meta or {}),
        )

    @staticmethod
    def _sources(sources: Sequence[str] | None, count: int) -> Sequence[str]:
        if sources is None:
            return [str(index) for index in range(count)]
        if len(sources) != count:
            raise ValueError("Sources must be index-aligned to the predictions.")
        return sources

    def _evaluate_dimension(
        self,
        dimension: DimensionConfig,
        ground_truth: Sequence[Any],
        predictions: Sequence[Credibility],
        kind: GroundTruthKind,
        sources: Sequence[str] | None,
        binning: Binning,
        truth_scores: Sequence[Any] | None = None,
    ) -> list[DimensionEval]:
        keys = self._sources(sources=sources, count=len(predictions))
        if truth_scores is None:
            truth_scores = [None] * len(predictions)
        elif len(truth_scores) != len(predictions):
            raise ValueError("Truth scores must be index-aligned to the predictions.")
        results: list[DimensionEval] = []
        for source, truth, numeric, credibility in zip(
            keys, ground_truth, truth_scores, predictions
        ):
            predicted_score = dimension.score_of(credibility=credibility)
            predicted_reduced = self._predicted_reduced(
                dimension=dimension, score=predicted_score, binning=binning
            )
            truth_reduced, truth_score = self._truth_reduced(
                dimension=dimension,
                truth=truth,
                kind=kind,
                binning=binning,
                truth_score=numeric,
            )
            unmapped = truth_reduced == UNMAPPED
            correct = (
                None
                if predicted_reduced is None or unmapped
                else predicted_reduced == truth_reduced
            )
            results.append(
                DimensionEval(
                    source=source,
                    predicted_score=predicted_score,
                    predicted_reduced=predicted_reduced,
                    predicted_label=dimension.label_at(
                        binning=binning, reduced=predicted_reduced
                    ),
                    truth_score=truth_score,
                    truth_reduced=truth_reduced,
                    truth_label=dimension.label_at(
                        binning=binning, reduced=truth_reduced
                    )
                    or str(truth or "").strip(),
                    correct=correct,
                    unmapped=unmapped,
                )
            )
        return results

    def _predicted_reduced(
        self, dimension: DimensionConfig, score: float | None, binning: Binning
    ) -> float | None:
        if score is None:
            return None
        return self.scaler.rescale(
            labels=[dimension.clamp(score=score)],
            from_scale="full_scale",
            to_scale="reduced_scale",
            target_type=dimension.target_type,
            binning=binning,
        )[0]

    def _truth_reduced(
        self,
        dimension: DimensionConfig,
        truth: Any,
        kind: GroundTruthKind,
        binning: Binning,
        truth_score: Any = None,
    ) -> tuple[float, float | None]:
        if kind == "numeric":
            score = _as_float(value=truth)
            if score is None:
                return UNMAPPED, None
            return self._numeric_reduced(
                dimension=dimension, score=score, binning=binning
            )

        score = _as_float(value=truth_score) if self.numeric_truth_fallback else None
        finest = dimension.finest_binning(kind=kind)
        reduced = self.scaler.nominal_to_reduced_numeric(
            nominal=[str(truth or "").strip()],
            target_type=dimension.target_type,
            current_binning=finest,
        )[0]
        if reduced == UNMAPPED:
            if score is None:
                return UNMAPPED, None
            return self._numeric_reduced(
                dimension=dimension, score=score, binning=binning
            )
        collapsed = self._collapse(
            dimension=dimension, reduced=reduced, source=finest, target=binning
        )
        return collapsed, score

    def _numeric_reduced(
        self, dimension: DimensionConfig, score: float, binning: Binning
    ) -> tuple[float, float | None]:
        clamped = dimension.clamp(score=score)
        if self.scaler.is_unrepresentable(
            score=clamped, target_type=dimension.target_type, binning=binning
        ):
            return UNMAPPED, score
        reduced = self.scaler.rescale(
            labels=[clamped],
            from_scale="full_scale",
            to_scale="reduced_scale",
            target_type=dimension.target_type,
            binning=binning,
        )[0]
        return reduced, score

    def _collapse(
        self,
        dimension: DimensionConfig,
        reduced: float,
        source: Binning,
        target: Binning,
    ) -> float:
        if source == target:
            return reduced
        full = self.scaler.rescale(
            labels=[reduced],
            from_scale="reduced_scale",
            to_scale="full_scale",
            target_type=dimension.target_type,
            binning=source,
        )[0]
        if self.scaler.is_unrepresentable(
            score=full, target_type=dimension.target_type, binning=target
        ):
            return UNMAPPED
        return self.scaler.rescale(
            labels=[full],
            from_scale="full_scale",
            to_scale="reduced_scale",
            target_type=dimension.target_type,
            binning=target,
        )[0]

    @staticmethod
    def _scored(evaluations: Iterable[DimensionEval]) -> list[DimensionEval]:
        return [item for item in evaluations if item.correct is not None]

    def _metrics(
        self,
        dimension: DimensionConfig,
        by_binning: Mapping[Binning, list[DimensionEval]],
        kind: GroundTruthKind,
    ) -> dict[str, Any]:
        finest = dimension.finest_binning(kind=kind)
        finest_evals = by_binning[finest]
        scored = self._scored(evaluations=finest_evals)

        metrics: dict[str, dict[str, float | None]] = {}
        for binning, evaluations in by_binning.items():
            matches = self._scored(evaluations=evaluations)
            metrics[binning] = {
                "n_scored": len(matches),
                **(
                    self.scorer.score(
                        pred=[item.predicted_reduced for item in matches],
                        target=[item.truth_reduced for item in matches],
                        metrics=["accuracy", "mse", "mae"],
                    )
                    if matches
                    else {"accuracy": None, "mse": None, "mae": None}
                ),
            }

        unmapped = [item for item in finest_evals if item.unmapped]
        return {
            "n": len(finest_evals),
            "n_scored": len(scored),
            "n_unpredicted": sum(
                1 for item in finest_evals if item.predicted_reduced is None
            ),
            "finest_binning": finest,
            "scale": "reduced_scale",
            "by_binning": metrics,
            "unmapped": {
                "n": len(unmapped),
                "truth_labels": dict(
                    Counter(item.truth_label for item in unmapped).most_common()
                ),
                "predicted_labels": dict(
                    Counter(
                        item.predicted_label
                        for item in unmapped
                        if item.predicted_label
                    ).most_common()
                ),
            },
        }

    def _confusion(
        self,
        dimension: DimensionConfig,
        evaluations: Sequence[DimensionEval],
        binning: Binning,
    ) -> dict[str, Any]:
        scored = self._scored(evaluations=evaluations)
        labels = dimension.labels(binning=binning)
        counts = Counter((item.predicted_label, item.truth_label) for item in scored)
        return {
            "labels": labels,
            "matrix": [
                [counts.get((predicted, truth), 0) for truth in labels]
                for predicted in labels
            ],
            "correct": sum(counts.get((label, label), 0) for label in labels),
            "n": len(scored),
        }


def _cells(item: DimensionEval) -> list[Any]:
    return [
        "" if item.correct is None else item.correct,
        item.predicted_label,
        item.truth_label,
        "" if item.predicted_score is None else f"{item.predicted_score:g}",
        "" if item.predicted_reduced is None else int(item.predicted_reduced),
        "" if item.unmapped else int(item.truth_reduced),
        "" if item.truth_score is None else f"{item.truth_score:g}",
        item.unmapped,
    ]


def _num(value: float | None) -> str:
    return "" if value is None else f"{value:g}"


def _label(value: str | None) -> str:
    return "" if value is None else str(value)


def _pretty(label: str) -> str:
    return label.replace("_", " ").title()


@dataclass(frozen=True)
class SubDimensionTable:
    columns: SubDimensionColumns
    ratings: list[dict[str, float]] = field(default_factory=list)
    confidences: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def of(
        cls, dimension: DimensionConfig, predictions: Sequence[Credibility]
    ) -> SubDimensionTable:
        columns = SUB_DIMENSION_COLUMNS_BY_NAME[dimension.name]
        return cls(
            columns=columns,
            ratings=[
                dict(columns.ratings(credibility=prediction))
                for prediction in predictions
            ],
            confidences=[
                dict(columns.confidences(credibility=prediction))
                for prediction in predictions
            ],
        )

    @property
    def header(self) -> list[str]:
        return [
            *(f"{self.columns.rating_prefix}{key}" for key in self._rating_keys),
            *(
                f"{self.columns.confidence_prefix}{key}"
                for key in self._confidence_keys
            ),
        ]

    def row(self, index: int) -> list[str]:
        ratings = self.ratings[index] if index < len(self.ratings) else {}
        confidences = self.confidences[index] if index < len(self.confidences) else {}
        return [
            *(_num(value=ratings.get(key)) for key in self._rating_keys),
            *(_label(value=confidences.get(key)) for key in self._confidence_keys),
        ]

    @property
    def _rating_keys(self) -> list[str]:
        return self._keys(maps=self.ratings)

    @property
    def _confidence_keys(self) -> list[str]:
        return self._keys(maps=self.confidences)

    @staticmethod
    def _keys(maps: Sequence[Mapping[str, Any]]) -> list[str]:
        keys: list[str] = []
        for mapping in maps:
            for key in mapping:
                if key not in keys:
                    keys.append(key)
        return keys


@dataclass(frozen=True)
class EvaluationResult:
    kind: GroundTruthKind
    sources: list[str]
    evaluations: dict[str, dict[Binning, list[DimensionEval]]]
    metrics: dict[str, dict[str, Any]]
    confusions: dict[str, dict[Binning, dict[str, Any]]]
    meta: dict[str, Any]
    sub_dimensions: dict[str, SubDimensionTable] = field(default_factory=dict)

    def _tables(self) -> list[SubDimensionTable]:
        return [
            table
            for dimension in DIMENSIONS
            if (table := self.sub_dimensions.get(dimension.name)) is not None
        ]

    def finest(self, dimension: DimensionConfig) -> list[DimensionEval]:
        return self.evaluations[dimension.name][
            dimension.finest_binning(kind=self.kind)
        ]

    def to_csv(self, path: Path) -> Path:
        tables = self._tables()
        header = ["source"]
        for dimension in DIMENSIONS:
            header += [
                f"{dimension.name}_correct",
                f"{dimension.name}_predicted_label",
                f"{dimension.name}_truth_label",
                f"{dimension.name}_predicted_score",
                f"{dimension.name}_predicted_bin",
                f"{dimension.name}_truth_bin",
                f"{dimension.name}_truth_score",
                f"{dimension.name}_unmapped",
            ]
        for table in tables:
            header += table.header
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for index, (factuality, bias) in enumerate(
                zip(self.finest(dimension=FACTUALITY), self.finest(dimension=BIAS))
            ):
                writer.writerow(
                    [
                        factuality.source,
                        *_cells(item=factuality),
                        *_cells(item=bias),
                        *(cell for table in tables for cell in table.row(index=index)),
                    ]
                )
        return path

    def to_json(self, path: Path) -> Path:
        path.write_text(
            json.dumps(
                {
                    "meta": self.meta,
                    "ground_truth_kind": self.kind,
                    "metrics": self.metrics,
                    "confusions": self.confusions,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return path

    def summary_text(self) -> str:
        lines = [
            f"\n{'─' * 68}",
            f"  {self.meta.get('name', 'Evaluation')}   ·   "
            f"{self.meta.get('model', '?')}",
            f"  n = {len(self.sources)}   ·   ground truth: {self.kind}",
            f"{'─' * 68}",
        ]
        for dimension in DIMENSIONS:
            stats = self.metrics[dimension.name]
            lines.append(f"\n  {dimension.name.capitalize()}")
            lines.append(
                f"    scored {stats['n_scored']}/{stats['n']}"
                f"   (no prediction: {stats['n_unpredicted']},"
                f" unmapped truth: {stats['unmapped']['n']})"
            )
            lines.append(
                f"    {'binning':>7}  {'scored':>7}  {'accuracy':>9}  {'mse':>8}"
                f"  {'mae':>8}   (errors in bin units)"
            )
            for binning, scores in stats["by_binning"].items():
                accuracy = scores["accuracy"]
                lines.append(
                    f"    {binning:>7}  "
                    f"{scores['n_scored']:>7}  "
                    f"{f'{100 * accuracy:.1f}%' if accuracy is not None else '—':>9}  "
                    f"{f'{scores["mse"]:.4f}' if scores['mse'] is not None else '—':>8}  "
                    f"{f'{scores["mae"]:.4f}' if scores['mae'] is not None else '—':>8}"
                )
            if stats["unmapped"]["n"]:
                buckets = ", ".join(
                    f"{label} ×{count}"
                    for label, count in stats["unmapped"]["truth_labels"].items()
                )
                lines.append(f"    unmapped bucket : {buckets}")
                predicted = stats["unmapped"]["predicted_labels"]
                if predicted:
                    spread = ", ".join(
                        f"{label} ×{count}" for label, count in predicted.items()
                    )
                    lines.append(f"      predicted as  : {spread}")
        return "\n".join(lines)

    def render_confusion_matrices(self, out_dir: Path) -> list[Path]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        title = (
            f"{self.meta.get('name', 'Evaluation')}  |  {self.meta.get('model', '?')}"
        )
        saved: list[Path] = []
        for dimension in DIMENSIONS:
            for binning, confusion in self.confusions[dimension.name].items():
                labels = [_pretty(label=label) for label in confusion["labels"]]
                matrix = np.array(confusion["matrix"])
                total = confusion["n"] or 1
                accuracy = 100 * confusion["correct"] / total

                side = max(6.0, 0.7 * len(labels) + 2)
                figure, axes = plt.subplots(figsize=(side, side))
                figure.suptitle(title, fontsize=11, fontweight="bold")
                axes.imshow(matrix, cmap="Blues", aspect="auto")
                axes.set_xticks(range(len(labels)))
                axes.set_yticks(range(len(labels)))
                axes.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
                axes.set_yticklabels(labels, fontsize=8)
                axes.set_xlabel("Ground truth", fontsize=9)
                axes.set_ylabel("Predicted", fontsize=9)
                axes.set_title(
                    f"{dimension.name.capitalize()} ({binning})  "
                    f"({confusion['correct']}/{confusion['n']} = {accuracy:.0f}%)",
                    fontsize=10,
                    fontweight="bold",
                )

                ceiling = matrix.max() or 1
                for row in range(len(labels)):
                    for column in range(len(labels)):
                        value = matrix[row, column]
                        axes.text(
                            column,
                            row,
                            str(value) if value else "·",
                            ha="center",
                            va="center",
                            fontsize=9,
                            color="white" if value > ceiling * 0.6 else "black",
                        )

                plt.tight_layout()
                path = out_dir / f"evaluation_confusion_{dimension.name}_{binning}.jpg"
                figure.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
                plt.close(figure)
                saved.append(path)
        return saved


class ResultsFile:
    def __init__(
        self,
        path: Path,
        kind: GroundTruthKind,
        key_column: str = "source_url",
    ):
        self.path = path
        self.kind = kind
        self.key_column = key_column
        with path.open(encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or []
            if key_column not in columns:
                raise SystemExit(
                    f"{path} has no {key_column!r} column (found: {', '.join(columns)})."
                )
            self.rows = [row for row in reader if (row.get(key_column) or "").strip()]

    @staticmethod
    def resolve(reference: str) -> Path:
        path = Path(reference)
        if path.is_dir():
            path = path / "results.csv"
        if not path.is_file():
            raise SystemExit(f"No results.csv at {path}. Run the experiment first.")
        return path

    @property
    def sources(self) -> list[str]:
        return [(row[self.key_column] or "").strip().lower() for row in self.rows]

    @property
    def credibilities(self) -> list[Credibility]:
        return [
            Credibility(
                score=_as_float(value=row.get("predicted_credibility")),
                factuality=Factuality(
                    score=_as_float(
                        value=FACTUALITY_RATING_COLUMNS.score(row=row)
                        or row.get("predicted_factuality")
                    ),
                    dimension_ratings=FACTUALITY_COLUMNS.parse_ratings(row=row)
                    | FACTUALITY_RATING_COLUMNS.parse_ratings(row=row),
                    dimension_confidences=FACTUALITY_COLUMNS.parse_confidences(row=row)
                    | FACTUALITY_RATING_COLUMNS.parse_confidences(row=row),
                ),
                bias=Bias(
                    score=_as_float(
                        value=BIAS_RATING_COLUMNS.score(row=row)
                        or row.get("predicted_bias")
                    ),
                    dimension_ratings=BIAS_COLUMNS.parse_ratings(row=row)
                    | BIAS_RATING_COLUMNS.parse_ratings(row=row),
                    dimension_confidences=BIAS_COLUMNS.parse_confidences(row=row)
                    | BIAS_RATING_COLUMNS.parse_confidences(row=row),
                ),
            )
            for row in self.rows
        ]

    def truth(self, dimension: DimensionConfig) -> list[Any]:
        return [row.get(dimension.column(kind=self.kind)) for row in self.rows]

    def truth_score(self, dimension: DimensionConfig) -> list[Any]:
        return [row.get(dimension.numeric_column) for row in self.rows]

    def meta(self) -> dict[str, Any]:
        experiment_json = self.path.parent / "experiment.json"
        if experiment_json.is_file():
            experiment = json.loads(experiment_json.read_text(encoding="utf-8"))
            return {
                "name": experiment.get("name", self.path.parent.name),
                "model": experiment.get("config", {})
                .get("provider", {})
                .get("model", "?"),
                "experiment_id": experiment.get("experiment_id"),
            }
        return {"name": self.path.parent.name, "model": "?", "experiment_id": None}


def _combine(metas: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    names = list(dict.fromkeys(meta["name"] for meta in metas))
    models = list(dict.fromkeys(meta["model"] for meta in metas))
    ids = [meta["experiment_id"] for meta in metas]
    return {
        "name": " + ".join(names),
        "model": " + ".join(models),
        "experiment_id": ids[0] if len(ids) == 1 else ids,
    }


def evaluate_results(
    references: Sequence[str],
    kind: GroundTruthKind,
    out_dir: Path | None = None,
    key_column: str = "source_url",
    numeric_truth_fallback: bool = False,
) -> EvaluationResult:
    files = [
        ResultsFile(
            path=ResultsFile.resolve(reference=reference),
            kind=kind,
            key_column=key_column,
        )
        for reference in references
    ]

    sources: list[str] = []
    credibilities: list[Credibility] = []
    factuality_truth: list[Any] = []
    bias_truth: list[Any] = []
    factuality_scores: list[Any] = []
    bias_scores: list[Any] = []
    for results in files:
        sources += results.sources
        credibilities += results.credibilities
        factuality_truth += results.truth(dimension=FACTUALITY)
        bias_truth += results.truth(dimension=BIAS)
        factuality_scores += results.truth_score(dimension=FACTUALITY)
        bias_scores += results.truth_score(dimension=BIAS)

    metas = [results.meta() for results in files]
    result = Evaluator(numeric_truth_fallback=numeric_truth_fallback).evaluate(
        factuality_ground_truth=factuality_truth,
        bias_ground_truth=bias_truth,
        predictions=credibilities,
        kind=kind,
        sources=sources,
        meta=_combine(metas=metas),
        factuality_truth_scores=factuality_scores,
        bias_truth_scores=bias_scores,
    )

    if out_dir is None:
        if len(files) == 1:
            out_dir = files[0].path.parent
        else:
            tag = "+".join(
                (meta["experiment_id"] or meta["name"])[:8] for meta in metas
            )
            out_dir = RUNS_DIR / "_combined" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print(result.summary_text())
    written = [
        result.to_csv(path=out_dir / "evaluation.csv"),
        result.to_json(path=out_dir / "evaluation.json"),
        *result.render_confusion_matrices(out_dir=out_dir),
    ]
    print()
    for path in written:
        print(f"Saved → {path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "results",
        nargs="+",
        help="One or more results.csv files (or run directories containing one). "
        "Multiple are pooled into a single combined evaluation.",
    )
    parser.add_argument(
        "--gt-kind",
        required=True,
        choices=["nominal", "numeric"],
        help="Whether the ground-truth columns hold nominal labels "
        "(factual_reporting, bias) or full-scale numbers "
        "(factual_reporting_score, bias_score).",
    )
    parser.add_argument(
        "--numeric-truth-fallback",
        action="store_true",
        help="With nominal truth, place labels the Scaler has no bin for "
        "(bias Questionable, Conspiracy-Pseudoscience) by binning their "
        "bias_score / factual_reporting_score instead of dropping the source.",
    )
    parser.add_argument(
        "--key-column",
        default="source_url",
        help="Column holding the source key (default: source_url).",
    )
    parser.add_argument(
        "--out",
        help="Output directory (default: the run dir for a single results file, "
        "else experiments/runs/_combined/<ids>).",
    )
    args = parser.parse_args()

    evaluate_results(
        references=args.results,
        kind=args.gt_kind,
        out_dir=Path(args.out) if args.out else None,
        key_column=args.key_column,
        numeric_truth_fallback=args.numeric_truth_fallback,
    )


if __name__ == "__main__":
    main()
