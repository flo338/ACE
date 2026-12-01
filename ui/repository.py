from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from enum import StrEnum
from math import ceil
from pathlib import Path
from urllib.parse import urlencode

from ace.credibility_estimation.methods.models import DimensionRating
from ui.catalog import Target
from ui.statistics import UNKNOWN, Observation

PAGE_SIZE = 50
SORTS: dict[str, str] = {"name": "Name", "score": "Score", "newest": "Newest"}


@dataclass(frozen=True, kw_only=True)
class MethodOption:
    id: int
    name: str
    backbone: str


@dataclass(frozen=True, kw_only=True)
class RatingSummary:
    id: int
    source: str
    url: str | None
    method: str
    model: str
    score: float | None
    label: StrEnum | None
    created_at: str


@dataclass(frozen=True, kw_only=True)
class RatingDetail:
    id: int
    target: Target
    source: str
    url: str | None
    method: str
    model: str
    description: str
    created_at: str
    rating: DimensionRating
    cost_usd: float | None


class RatingsRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def methods(self, target: Target) -> list[MethodOption]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT DISTINCT m.method_id, m.name, m.backbone FROM {target.table.name} r "
                "JOIN methods m ON m.method_id = r.method_id ORDER BY m.backbone, m.name"
            ).fetchall()
        return [
            MethodOption(
                id=row["method_id"], name=row["name"], backbone=row["backbone"]
            )
            for row in rows
        ]

    def summaries(
        self, *, target: Target, text: str = "", method_id: int | None = None
    ) -> list[RatingSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT r.id, r.{target.table.score_field} AS score, r.created_at, "
                "s.source_name, s.source_url, s.domain, m.name AS method, m.backbone "
                f"FROM {target.table.name} r "
                "JOIN sources s ON s.id = r.source_pk "
                "JOIN methods m ON m.method_id = r.method_id "
                "WHERE (:text = '' OR instr(lower(s.source_name), :text) "
                "OR instr(lower(s.source_url), :text) OR instr(lower(s.domain), :text)) "
                "AND (:method_id IS NULL OR r.method_id = :method_id)",
                {"text": text.strip().lower(), "method_id": method_id},
            ).fetchall()
        return [
            RatingSummary(
                id=row["id"],
                source=row["source_name"] or row["domain"] or row["source_url"],
                url=row["source_url"],
                method=row["method"],
                model=row["backbone"],
                score=row["score"],
                label=target.label(row["score"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def detail(self, *, target: Target, rating_id: int) -> RatingDetail | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT r.*, s.source_name, s.source_url, s.domain, "
                "m.name AS method, m.backbone, m.description "
                f"FROM {target.table.name} r "
                "JOIN sources s ON s.id = r.source_pk "
                "JOIN methods m ON m.method_id = r.method_id WHERE r.id = ?",
                (rating_id,),
            ).fetchone()
            if row is None:
                return None
            cost = conn.execute(
                "SELECT SUM(json_extract(d.details, '$.telemetry.cost_usd')) "
                "FROM rating_dimensions d JOIN ratings x ON x.id = d.rating_id "
                "WHERE x.source_pk = ? AND x.method_id = ? AND d.target = ?",
                (row["source_pk"], row["method_id"], target.key),
            ).fetchone()[0]
        return RatingDetail(
            id=row["id"],
            target=target,
            source=row["source_name"] or row["domain"] or row["source_url"],
            url=row["source_url"],
            method=row["method"],
            model=row["backbone"],
            description=row["description"],
            created_at=row["created_at"],
            rating=target.rating.from_dict(dict(row)),
            cost_usd=cost,
        )

    def observations(self, target: Target) -> list[Observation]:
        own = "country" in target.table.metadata_fields
        country = "r.country" if own else "meta.country"
        media_type = "r.media_type" if own else "meta.media_type"
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT r.*, {country} AS meta_country, {media_type} AS meta_media_type, "
                "m.name AS method, m.backbone "
                f"FROM {target.table.name} r "
                "JOIN methods m ON m.method_id = r.method_id "
                "LEFT JOIN (SELECT source_pk, MAX(country) AS country, "
                "MAX(media_type) AS media_type FROM factuality_ratings "
                "GROUP BY source_pk) meta ON meta.source_pk = r.source_pk "
                f"WHERE r.{target.table.score_field} IS NOT NULL"
            ).fetchall()
        dimensions = target.table.dimensions
        return [
            Observation(
                score=row[target.table.score_field],
                method_id=row["method_id"],
                method=row["method"],
                model=row["backbone"],
                country=(row["meta_country"] or "").strip() or UNKNOWN,
                media_type=(row["meta_media_type"] or "").strip() or UNKNOWN,
                label=target.label(row[target.table.score_field]),
                ratings={key: row[f"{key}_rating"] for key in dimensions},
                confidences={key: row[f"{key}_confidence"] for key in dimensions},
                source_pk=row["source_pk"],
            )
            for row in rows
        ]

    def _connect(self) -> closing[sqlite3.Connection]:
        conn = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return closing(conn)


@dataclass(frozen=True, kw_only=True)
class RatingsPage:
    rows: list[RatingSummary]
    total: int
    page: int
    pages: int


@dataclass(frozen=True, kw_only=True)
class RatingsQuery:
    target: Target
    text: str = ""
    method_id: int | None = None
    label: str = ""
    sort: str = "name"
    page: int = 1

    @classmethod
    def parse(
        cls, *, target: Target, text: str, method: str, label: str, sort: str, page: str
    ) -> RatingsQuery:
        return cls(
            target=target,
            text=text.strip(),
            method_id=int(method) if method.isdigit() else None,
            label=label if label in target.levels else "",
            sort=sort if sort in SORTS else "name",
            page=int(page) if page.isdigit() else 1,
        )

    def apply(self, summaries: list[RatingSummary]) -> RatingsPage:
        rows = [row for row in summaries if not self.label or row.label == self.label]
        if self.sort == "score":
            rows.sort(key=lambda row: (row.score is None, row.score or 0.0))
        elif self.sort == "newest":
            rows.sort(key=lambda row: (row.created_at, row.id), reverse=True)
        else:
            rows.sort(key=lambda row: (row.source or "").casefold())
        pages = max(1, ceil(len(rows) / PAGE_SIZE))
        page = min(max(self.page, 1), pages)
        start = (page - 1) * PAGE_SIZE
        return RatingsPage(
            rows=rows[start : start + PAGE_SIZE],
            total=len(rows),
            page=page,
            pages=pages,
        )

    def url(self, **changes: object) -> str:
        query = replace(self, **changes)
        params = {
            "target": query.target.key,
            "q": query.text,
            "method": query.method_id or "",
            "label": query.label,
            "sort": query.sort if query.sort != "name" else "",
            "page": query.page if query.page > 1 else "",
        }
        return "/ratings?" + urlencode({k: v for k, v in params.items() if v})
