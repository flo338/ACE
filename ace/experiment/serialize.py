from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import yaml
from ace.credibility_estimation import to_jsonable
from ace.credibility_estimation.methods.models import (
    BiasRating,
    Credibility,
    DimensionRating,
    FactualityRating,
    confidence_score,
)

from ace.experiment.core import ExperimentResult, ItemResult

PREDICTION_COLUMNS = (
    "predicted_credibility",
    "predicted_factuality",
    "predicted_bias",
)

METADATA_COLUMNS: dict[str, str] = {
    "predicted_source_name": "source_name",
    "predicted_country": "country",
    "predicted_media_type": "media_type",
}


@dataclass(frozen=True)
class SubDimensionColumns:
    attribute: str
    rating_prefix: str
    confidence_prefix: str

    def ratings(self, credibility: Credibility | None) -> Mapping[str, float]:
        return self._mapping(credibility=credibility, attr="dimension_ratings")

    def confidences(self, credibility: Credibility | None) -> Mapping[str, str]:
        return self._mapping(credibility=credibility, attr="dimension_confidences")

    def rating_keys(self, credibilities: Iterable[Credibility | None]) -> list[str]:
        return self._keys(credibilities=credibilities, attr="dimension_ratings")

    def confidence_keys(self, credibilities: Iterable[Credibility | None]) -> list[str]:
        return self._keys(credibilities=credibilities, attr="dimension_confidences")

    def parse_ratings(self, row: Mapping[str, Any]) -> dict[str, float]:
        ratings: dict[str, float] = {}
        for key, value in self._cells(row=row, prefix=self.rating_prefix):
            try:
                ratings[key] = float(str(value).strip())
            except (TypeError, ValueError):
                continue
        return ratings

    def parse_confidences(self, row: Mapping[str, Any]) -> dict[str, float]:
        confidences: dict[str, float] = {}
        for key, value in self._cells(row=row, prefix=self.confidence_prefix):
            if (score := confidence_score(value)) is not None:
                confidences[key] = score
        return confidences

    def _mapping(self, credibility: Credibility | None, attr: str) -> Mapping[str, Any]:
        if credibility is None:
            return {}
        return getattr(getattr(credibility, self.attribute), attr)

    def _keys(
        self, credibilities: Iterable[Credibility | None], attr: str
    ) -> list[str]:
        keys: list[str] = []
        for credibility in credibilities:
            for key in self._mapping(credibility=credibility, attr=attr):
                if key not in keys:
                    keys.append(key)
        return keys

    @staticmethod
    def _cells(row: Mapping[str, Any], prefix: str) -> Iterator[tuple[str, Any]]:
        for column, value in row.items():
            if column and column.startswith(prefix):
                yield column[len(prefix) :], value


@dataclass(frozen=True)
class RatingColumns:
    rating: type[DimensionRating]
    item_field: str
    prefix: str = "predicted_"

    @property
    def columns(self) -> list[str]:
        return [f"{self.prefix}{field.name}" for field in fields(self.rating)]

    def present(self, row: Mapping[str, Any]) -> bool:
        return f"{self.prefix}{self.rating.SCORE}" in row

    def cells(self, rating: DimensionRating | None) -> list[str]:
        return [
            ""
            if (value := getattr(rating, field.name, None)) is None
            else repr(value)
            if isinstance(value, float)
            else str(value)
            for field in fields(self.rating)
        ]

    def score(self, row: Mapping[str, Any]) -> Any:
        return row.get(f"{self.prefix}{self.rating.SCORE}")

    def parse_ratings(self, row: Mapping[str, Any]) -> dict[str, float]:
        ratings: dict[str, float] = {}
        if not self.present(row=row):
            return ratings
        for dimension in self.rating.DIMENSIONS:
            try:
                ratings[dimension] = float(
                    str(row.get(f"{self.prefix}{dimension}_rating")).strip()
                )
            except (TypeError, ValueError):
                continue
        return ratings

    def parse_confidences(self, row: Mapping[str, Any]) -> dict[str, float]:
        if not self.present(row=row):
            return {}
        return {
            dimension: score
            for dimension in self.rating.DIMENSIONS
            if (
                score := confidence_score(
                    row.get(f"{self.prefix}{dimension}_confidence")
                )
            )
            is not None
        }


FACTUALITY_RATING_COLUMNS = RatingColumns(
    rating=FactualityRating, item_field="factuality"
)
BIAS_RATING_COLUMNS = RatingColumns(rating=BiasRating, item_field="bias")
RATING_COLUMNS = (FACTUALITY_RATING_COLUMNS, BIAS_RATING_COLUMNS)


FACTUALITY_COLUMNS = SubDimensionColumns(
    attribute="factuality", rating_prefix="pred_", confidence_prefix="conf_"
)
BIAS_COLUMNS = SubDimensionColumns(
    attribute="bias", rating_prefix="bias_pred_", confidence_prefix="bias_conf_"
)
SUB_DIMENSION_COLUMNS = (FACTUALITY_COLUMNS, BIAS_COLUMNS)
SUB_DIMENSION_COLUMNS_BY_NAME: dict[str, SubDimensionColumns] = {
    columns.attribute: columns for columns in SUB_DIMENSION_COLUMNS
}


def new_run_dir(base_dir: str | Path, name: str) -> Path:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path(base_dir) / name / ts


def _input_row(item: ItemResult, key_column: str) -> dict[str, Any]:
    if isinstance(item.input, dict):
        return item.input
    return {key_column: item.input}


def _score(value: float | None) -> str:
    return "" if value is None else f"{value:g}"


def _label(value: str | None) -> str:
    return "" if value is None else str(value)


def _one_line(cells: Iterable[Any]) -> list[Any]:
    return [
        cell.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")
        if isinstance(cell, str)
        else cell
        for cell in cells
    ]


type DimensionKeys = dict[SubDimensionColumns, tuple[list[str], list[str]]]


def _dimension_cells(credibility: Credibility | None, keys: DimensionKeys) -> list[str]:
    cells: list[str] = []
    for columns, (rating_keys, confidence_keys) in keys.items():
        ratings = columns.ratings(credibility=credibility)
        confidences = columns.confidences(credibility=credibility)
        cells += [_score(value=ratings.get(key)) for key in rating_keys]
        cells += [_label(value=confidences.get(key)) for key in confidence_keys]
    return cells


def _dimension_columns(keys: DimensionKeys) -> list[str]:
    columns_names: list[str] = []
    for columns, (rating_keys, confidence_keys) in keys.items():
        columns_names += [f"{columns.rating_prefix}{key}" for key in rating_keys]
        columns_names += [
            f"{columns.confidence_prefix}{key}" for key in confidence_keys
        ]
    return columns_names


def write_results_csv(
    result: ExperimentResult,
    out_dir: str | Path,
    key_column: str = "source_url",
) -> Path:
    path = Path(out_dir) / "results.csv"
    write_items_csv(items=result.items, path=path, key_column=key_column)
    return path


def write_items_csv(
    items: Sequence[ItemResult], path: str | Path, key_column: str = "source_url"
) -> None:
    rows = [_input_row(item=item, key_column=key_column) for item in items]

    input_columns: list[str] = [key_column]
    for row in rows:
        for column in row:
            if column not in input_columns:
                input_columns.append(column)

    for columns in RATING_COLUMNS:
        ratings = [getattr(item, columns.item_field) for item in items]
        if all(rating is None for rating in ratings):
            continue
        with Path(path).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([*input_columns, *columns.columns, "error"])
            for item, row, rating in zip(items, rows, ratings):
                writer.writerow(
                    _one_line(
                        cells=[
                            *(row.get(column, "") for column in input_columns),
                            *columns.cells(rating=rating),
                            item.error or "",
                        ]
                    )
                )
        return

    credibilities = [item.credibility for item in items]
    keys: DimensionKeys = {
        columns: (
            columns.rating_keys(credibilities=credibilities),
            columns.confidence_keys(credibilities=credibilities),
        )
        for columns in SUB_DIMENSION_COLUMNS
    }

    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                *input_columns,
                *PREDICTION_COLUMNS,
                *_dimension_columns(keys=keys),
                *METADATA_COLUMNS,
                "error",
            ]
        )
        for item, row in zip(items, rows):
            credibility = item.credibility
            writer.writerow(
                _one_line(
                    cells=[
                        *(row.get(column, "") for column in input_columns),
                        _score(value=credibility.score if credibility else None),
                        _score(
                            value=credibility.factuality.score if credibility else None
                        ),
                        _score(value=credibility.bias.score if credibility else None),
                        *_dimension_cells(credibility=credibility, keys=keys),
                        *(
                            _label(value=getattr(credibility, attribute, None))
                            for attribute in METADATA_COLUMNS.values()
                        ),
                        item.error or "",
                    ]
                )
            )


def _write_config(config: dict[str, Any], out_dir: Path) -> None:
    if not config:
        return
    try:
        from omegaconf import OmegaConf

        (out_dir / "config.yaml").write_text(
            OmegaConf.to_yaml(OmegaConf.create(config)), encoding="utf-8"
        )
    except Exception:
        pass


class IncrementalSaver:
    SESSIONS = "sessions.jsonl"

    def __init__(
        self,
        out_dir: str | Path,
        key_column: str = "source_url",
        config: dict[str, Any] | None = None,
        items: Sequence[ItemResult] = (),
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.key_column = key_column
        self.items: list[ItemResult] = list(items)
        self._record_session(config=config or {})
        _write_config(config=config or {}, out_dir=self.out_dir)

    def _record_session(self, config: dict[str, Any]) -> None:
        path = self.out_dir / self.SESSIONS
        previous = self.out_dir / "config.yaml"
        records = []
        if not path.exists() and self.items and previous.exists():
            records.append(
                {
                    "started_at": None,
                    "done": [],
                    "config": yaml.safe_load(previous.read_text(encoding="utf-8")),
                }
            )
        records.append(
            {
                "started_at": datetime.now(UTC).isoformat(),
                "done": sorted(item.index for item in self.items),
                "config": config,
            }
        )
        with path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    @classmethod
    def resume(
        cls,
        out_dir: str | Path,
        inputs: Sequence[Any],
        key_column: str = "source_url",
        config: dict[str, Any] | None = None,
    ) -> IncrementalSaver:
        path = Path(out_dir) / "items.jsonl"
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
        records = []
        for number, line in enumerate(lines, start=1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if number < len(lines):
                    raise
        items = [ItemResult.from_jsonable(record) for record in records]
        finished = [item for item in items if item.error is None]
        for item in finished:
            if item.index >= len(inputs) or inputs[item.index] != item.input:
                raise ValueError(
                    f"item {item.index} of {path} is not the input at that"
                    " position; the run's inputs have changed"
                )

        saver = cls(
            out_dir=out_dir, key_column=key_column, config=config, items=finished
        )
        partial = path.with_name(f"{path.name}.partial")
        with partial.open("w", encoding="utf-8") as handle:
            for item in finished:
                handle.write(json.dumps(to_jsonable(item), ensure_ascii=False) + "\n")
        os.replace(partial, path)
        saver._write_results()
        return saver

    def add(self, item: ItemResult) -> None:
        self.items.append(item)
        with (self.out_dir / "items.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(to_jsonable(item), ensure_ascii=False) + "\n")
        self._write_results()

    def _write_results(self) -> None:
        path = self.out_dir / "results.csv"
        partial = path.with_name(f"{path.name}.partial")
        write_items_csv(
            items=sorted(self.items, key=lambda saved: saved.index),
            path=partial,
            key_column=self.key_column,
        )
        os.replace(partial, path)


def save_experiment(
    result: ExperimentResult,
    out_dir: str | Path,
    key_column: str = "source_url",
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_results_csv(result=result, out_dir=out_dir, key_column=key_column)

    (out_dir / "experiment.json").write_text(
        json.dumps(to_jsonable(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as fh:
        for item in result.items:
            fh.write(json.dumps(to_jsonable(item), ensure_ascii=False) + "\n")

    _write_config(config=result.config, out_dir=out_dir)

    return out_dir


def load_experiment(out_dir: str | Path) -> dict:
    return json.loads((Path(out_dir) / "experiment.json").read_text(encoding="utf-8"))
