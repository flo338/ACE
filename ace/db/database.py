from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ace.env import REPO_ROOT
from ace.socials.url import parse_url

DB_PATH = REPO_ROOT / "data" / "ace.sqlite"


RATING_FIELDS: tuple[str, ...] = (
    "bias",
    "country",
    "factual_reporting",
    "media_type",
    "credibility",
)

# MBFC's numeric scores behind the labels, stored as REAL: ``bias_score`` on the
# signed -10..10 scale, ``factual_reporting_score`` on 0..10 where *lower* is
# more factual (see ``ace/scoring/scaling.py``).
RATING_SCORE_FIELDS: tuple[str, ...] = ("bias_score", "factual_reporting_score")

RATING_EXTRA_FIELDS: tuple[str, ...] = ("ref_url", "meta", "date_published")

RATING_COLUMNS: tuple[str, ...] = (
    *RATING_FIELDS,
    *RATING_SCORE_FIELDS,
    *RATING_EXTRA_FIELDS,
)

FACTUALITY_DIMENSIONS: dict[str, str] = {
    "transparency": "Transparency",
    "failed_fact_checks": "Failed Fact-Checks",
    "reputation": "Reputation",
    "sourcing_quality": "Sourcing Quality",
    "headlines_quality": "Headlines Quality",
}

FACTUALITY_METADATA_FIELDS: tuple[str, ...] = (
    "name",
    "ownership",
    "funding",
    "authors",
    "mission",
    "media_type",
    "country",
    "facebook_handle",
    "instagram_handle",
    "twitter_handle",
    "tiktok_handle",
)


@dataclass(frozen=True, kw_only=True)
class TargetRatingTable:
    """One target's flat rating per (source, method): its table and its mirror.

    Attributes:
        name: The table's name.
        target: The target the ratings score.
        dimensions: The rated dimensions with their titles, in report order.
        score_field: The column holding the method's prediction.
        rating_column: The ``ratings`` column the score is mirrored into.
        metadata_fields: The source metadata columns, ahead of the dimensions'.
        metadata_dimension: The dimension whose ``rating_dimensions`` row
            carries the metadata.
        mirrored_metadata: The metadata also written to ``ratings``.
    """

    name: str
    target: DimensionTarget
    dimensions: Mapping[str, str]
    score_field: str
    rating_column: str
    metadata_fields: tuple[str, ...] = ()
    metadata_dimension: str | None = None
    mirrored_metadata: tuple[str, ...] = ()

    @property
    def fields(self) -> tuple[str, ...]:
        return (
            *self.metadata_fields,
            *(
                f"{dimension}_{part}"
                for dimension in self.dimensions
                for part in ("rating", "confidence", "explanation")
            ),
            self.score_field,
        )

    @property
    def ddl(self) -> str:
        columns = ",\n    ".join(
            f"{f} REAL"
            if f.endswith(("_rating", "_confidence", "_score"))
            else f"{f} TEXT"
            for f in self.fields
        )
        return f"""
CREATE TABLE {self.name} (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    source_pk  INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    method_id  INTEGER NOT NULL REFERENCES methods(method_id) ON DELETE CASCADE,
    {columns},
    created_at TEXT NOT NULL,   -- ISO 8601 UTC
    UNIQUE (source_pk, method_id)
);
CREATE INDEX idx_{self.name}_method ON {self.name}(method_id);
CREATE INDEX idx_{self.name}_source ON {self.name}(source_pk);
"""

    def upsert(
        self,
        conn: sqlite3.Connection,
        *,
        source_pk: int,
        method_id: int,
        created_at: str | None = None,
        **fields: float | str | None,
    ) -> int:
        """Insert or replace a method's rating of a source; return its ``id``.

        Every column is rewritten, a field not passed as ``NULL``, and the
        :attr:`dependent` rows written from the old rating are dropped. The
        caller is responsible for committing.

        Args:
            source_pk: ``sources.id`` the rating belongs to.
            method_id: ``methods.method_id`` that produced the rating.
            created_at: ISO 8601 UTC timestamp; defaults to now.
            **fields: Any subset of :attr:`fields`.

        Raises:
            ValueError: If a field is not a column of the table.
        """
        unknown = set(fields) - set(self.fields)
        if unknown:
            raise ValueError(
                f"Unknown {self.target} rating column(s): {sorted(unknown)}"
            )

        cols = (*self.fields, "created_at")
        set_clause = ", ".join(f"{c} = excluded.{c}" for c in cols)
        conn.execute(
            f"INSERT INTO {self.name} (source_pk, method_id, {', '.join(cols)}) "
            f"VALUES ({', '.join('?' for _ in range(len(cols) + 2))}) "
            f"ON CONFLICT(source_pk, method_id) DO UPDATE SET {set_clause}",
            (
                source_pk,
                method_id,
                *(fields.get(c) for c in self.fields),
                created_at or _now(),
            ),
        )
        row = conn.execute(
            f"SELECT id FROM {self.name} WHERE source_pk = ? AND method_id = ?",
            (source_pk, method_id),
        ).fetchone()
        return row[0]

    def store(
        self,
        conn: sqlite3.Connection,
        *,
        method_id: int,
        fields: Mapping[str, Any],
        source_url: str | None = None,
        source_pk: int | None = None,
        dimensions: Mapping[str, Mapping[str, Any]] | None = None,
        created_at: str | None = None,
    ) -> int:
        """Store a method's prediction for a source; return its ``id`` in the table.

        The prediction is also filed in ``ratings`` (the score under
        :attr:`rating_column`) and ``rating_dimensions``. The caller is
        responsible for committing.

        Args:
            method_id: ``methods.method_id`` that produced the prediction.
            fields: The prediction, keyed by :attr:`fields`.
            source_url: The rated source, created when unknown; ignored when
                *source_pk* is given.
            source_pk: The rated source's ``sources.id``.
            dimensions: Per :attr:`dimensions` key, what the sub-agent gave
                besides its rating: its nominal ``label`` and any further
                entries (e.g. ``telemetry``), which go into the row's ``details``.
            created_at: ISO 8601 UTC timestamp; defaults to now.

        Raises:
            ValueError: If neither *source_url* nor *source_pk* is given.
        """
        created_at = created_at or _now()
        if source_pk is None:
            if source_url is None:
                raise ValueError(
                    f"store_{self.target}_rating needs a source_url or source_pk"
                )
            source_pk = get_or_create_source(
                conn, source_url=source_url, source_name=fields.get("name")
            )
        rating_id = self.upsert(
            conn,
            source_pk=source_pk,
            method_id=method_id,
            created_at=created_at,
            **fields,
        )
        replace_rating_dimensions(
            conn,
            rating_id=upsert_rating_fields(
                conn,
                source_pk=source_pk,
                method_id=method_id,
                created_at=created_at,
                **{self.rating_column: fields.get(self.score_field)},
                **{name: fields.get(name) for name in self.mirrored_metadata},
            ),
            target=self.target,
            dimensions=self.rating_dimensions(fields=fields, extras=dimensions or {}),
        )
        return rating_id

    def rating_dimensions(
        self, *, fields: Mapping[str, Any], extras: Mapping[str, Mapping[str, Any]]
    ) -> list[RatingDimension]:
        metadata = {
            name: fields[name]
            for name in self.metadata_fields
            if fields.get(name) is not None
        }
        rows = []
        for dimension, title in self.dimensions.items():
            extra = extras.get(dimension, {})
            details = dict(metadata) if dimension == self.metadata_dimension else {}
            details |= {
                key: value
                for key, value in extra.items()
                if key != "label" and value is not None
            }
            rows.append(
                RatingDimension(
                    dimension=dimension,
                    title=title,
                    label=extra.get("label"),
                    rating=fields.get(f"{dimension}_rating"),
                    confidence=fields.get(f"{dimension}_confidence"),
                    aggregated=True,
                    reasoning=fields.get(f"{dimension}_explanation"),
                    details=details,
                )
            )
        return rows


FACTUALITY_RATINGS = TargetRatingTable(
    name="factuality_ratings",
    target="factuality",
    dimensions=FACTUALITY_DIMENSIONS,
    score_field="factuality_score",
    rating_column="factual_reporting",
    metadata_fields=FACTUALITY_METADATA_FIELDS,
    metadata_dimension="transparency",
    mirrored_metadata=("country", "media_type"),
)

FACTUALITY_RATING_FIELDS: tuple[str, ...] = FACTUALITY_RATINGS.fields

BIAS_RATING_DIMENSIONS: dict[str, str] = {
    "economic_system": "Economic System",
    "liberalism_vs_conservatism": "Liberalism vs. Conservatism",
    "news_reporting_balance": "News Reporting Balance",
    "editorial_bias": "Editorial Bias",
    "reputation": "Reputation",
}

BIAS_RATINGS = TargetRatingTable(
    name="bias_ratings",
    target="bias",
    dimensions=BIAS_RATING_DIMENSIONS,
    score_field="bias_score",
    rating_column="bias",
)

BIAS_RATING_FIELDS: tuple[str, ...] = BIAS_RATINGS.fields

_RATING_COLUMNS = ",\n    ".join(f"{f} TEXT" for f in RATING_FIELDS)
_RATING_SCORE_COLUMNS = ",\n    ".join(f"{f} REAL" for f in RATING_SCORE_FIELDS)

SOURCES_SCHEMA = """
CREATE TABLE sources (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id     INTEGER,   -- MBFC id; indexed but NOT unique (id collisions)
    source_name   TEXT,
    source_url    TEXT,
    domain        TEXT,       -- registered domain parsed from source_url (indexed)
    date_added    TEXT NOT NULL,   -- ISO 8601 UTC
    date_modified TEXT NOT NULL    -- ISO 8601 UTC
);
CREATE INDEX idx_sources_source_id  ON sources(source_id);
CREATE INDEX idx_sources_source_url ON sources(source_url);
CREATE INDEX idx_sources_domain     ON sources(domain);
"""

METHODS_SCHEMA = """
CREATE TABLE methods (
    method_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    backbone    TEXT NOT NULL,
    description TEXT NOT NULL
);
CREATE INDEX idx_methods_name ON methods(name);
"""

RATINGS_SCHEMA = f"""
CREATE TABLE ratings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    source_pk  INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    method_id  INTEGER NOT NULL REFERENCES methods(method_id) ON DELETE CASCADE,
    {_RATING_COLUMNS},
    {_RATING_SCORE_COLUMNS},
    ref_url        TEXT,    -- reference page for the rating (MBFC page for 'mbfc')
    meta           TEXT,    -- full agent report (markdown); NULL for MBFC
    date_published TEXT,    -- rating publish date; NULL until known
    created_at TEXT NOT NULL,   -- ISO 8601 UTC
    UNIQUE (source_pk, method_id)
);
CREATE INDEX idx_ratings_method      ON ratings(method_id);
CREATE INDEX idx_ratings_source_pk   ON ratings(source_pk);
CREATE INDEX idx_ratings_credibility ON ratings(credibility);
"""

# The sub-agent answers behind one rating: one row per (rating, target,
# dimension). ``ratings`` keeps the aggregate; ``aggregated`` says whether a
# dimension enters it, so dimensions rated for comparison only stay visible.
# ``rating`` is on the target's full scale (factuality 0..10, bias -10..10),
# ``confidence`` on 0..1; ``details`` is a JSON object of the fields only some
# dimensions report (the transparency agent's ownership, funding, ...).
RATING_DIMENSIONS_SCHEMA = """
CREATE TABLE rating_dimensions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    rating_id  INTEGER NOT NULL REFERENCES ratings(id) ON DELETE CASCADE,
    target     TEXT NOT NULL CHECK (target IN ('factuality', 'bias')),
    dimension  TEXT NOT NULL,      -- sub-agent key, e.g. 'transparency'
    title      TEXT NOT NULL,      -- display name, e.g. 'Failed Fact Checks'
    position   INTEGER NOT NULL,   -- the method's report order within the target
    label      TEXT,               -- the sub-agent's nominal answer
    rating     REAL,
    confidence REAL,
    aggregated INTEGER NOT NULL DEFAULT 1 CHECK (aggregated IN (0, 1)),
    reasoning  TEXT,               -- the sub-agent's rationale (markdown)
    details    TEXT,               -- JSON object; NULL when there are none
    UNIQUE (rating_id, target, dimension)
);
CREATE INDEX idx_rating_dimensions_rating ON rating_dimensions(rating_id);
"""


FACTUALITY_RATINGS_SCHEMA = FACTUALITY_RATINGS.ddl
BIAS_RATINGS_SCHEMA = BIAS_RATINGS.ddl


TABLE_DDL: dict[str, str] = {
    "sources": SOURCES_SCHEMA,
    "methods": METHODS_SCHEMA,
    "ratings": RATINGS_SCHEMA,
    "rating_dimensions": RATING_DIMENSIONS_SCHEMA,
    "factuality_ratings": FACTUALITY_RATINGS_SCHEMA,
    "bias_ratings": BIAS_RATINGS_SCHEMA,
}

SCHEMA = "\n".join(TABLE_DDL.values())


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open *db_path* with foreign keys, row-by-name access, and lock tolerance."""
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def ensure_schema(conn: sqlite3.Connection) -> list[str]:
    """Create any missing tables on an existing database; return their names.

    Idempotent and additive only: it never drops or rewrites data.
    """
    have = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    created: list[str] = []
    for name, ddl in TABLE_DDL.items():
        if name not in have:
            conn.executescript(ddl)
            created.append(name)
    conn.commit()
    return created


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def registered_domain(url: str | None) -> str | None:
    """Registered domain of *url* (``https://www.bild.de/x`` -> ``bild.de``).

    Returns ``None`` for empty / unparseable input (e.g. the literal ``"DEAD"``
    placeholder URLs), so callers can store ``NULL`` rather than junk.
    """
    if not url:
        return None
    parsed = parse_url(url)
    if parsed is None or not parsed.registered_domain:
        return None
    return parsed.registered_domain.lower()


def add_source(
    conn: sqlite3.Connection,
    *,
    source_name: str | None = None,
    source_url: str | None = None,
    source_id: int | None = None,
    date_added: str | None = None,
    date_modified: str | None = None,
) -> int:
    """Insert a row into ``sources`` and return its autoincrement ``id``.

    ``domain`` is derived from ``source_url``. ``date_added`` / ``date_modified``
    default to the current UTC time. The caller is responsible for committing.
    """
    now = _now()
    cur = conn.execute(
        "INSERT INTO sources "
        "(source_id, source_name, source_url, domain, date_added, date_modified) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            source_id,
            source_name,
            source_url,
            registered_domain(source_url),
            date_added or now,
            date_modified or now,
        ),
    )
    return cur.lastrowid


def add_method(
    conn: sqlite3.Connection,
    *,
    name: str,
    backbone: str,
    description: str,
) -> int:
    """Insert a row into ``methods`` and return its autoincrement ``method_id``.

    The caller is responsible for committing.
    """
    cur = conn.execute(
        "INSERT INTO methods (name, backbone, description) VALUES (?, ?, ?)",
        (name, backbone, description),
    )
    return cur.lastrowid


def get_source_by_url(conn: sqlite3.Connection, source_url: str) -> int | None:
    """Return the ``id`` of the first source with *source_url*, or ``None``."""
    row = conn.execute(
        "SELECT id FROM sources WHERE source_url = ? ORDER BY id LIMIT 1",
        (source_url,),
    ).fetchone()
    return row[0] if row else None


def get_or_create_source(
    conn: sqlite3.Connection,
    *,
    source_url: str,
    source_name: str | None = None,
    source_id: int | None = None,
) -> int:
    """Return the ``source_pk`` for *source_url*, inserting the row if absent.

    The caller is responsible for committing.
    """
    pk = get_source_by_url(conn, source_url)
    if pk is not None:
        return pk
    return add_source(
        conn,
        source_name=source_name,
        source_url=source_url,
        source_id=source_id,
    )


def get_method_by_name(conn: sqlite3.Connection, name: str) -> int | None:
    """Return the ``method_id`` of the first method named *name*, or ``None``."""
    row = conn.execute(
        "SELECT method_id FROM methods WHERE name = ? ORDER BY method_id LIMIT 1",
        (name,),
    ).fetchone()
    return row[0] if row else None


def get_or_create_method(
    conn: sqlite3.Connection,
    *,
    name: str,
    backbone: str,
    description: str,
) -> int:
    """Return the ``method_id`` for *name*, inserting the row if absent.

    Methods are matched by ``name`` alone; ``backbone`` / ``description`` are
    only used when creating a new row. The caller is responsible for committing.
    """
    mid = get_method_by_name(conn, name)
    if mid is not None:
        return mid
    return add_method(conn, name=name, backbone=backbone, description=description)


def upsert_rating_fields(
    conn: sqlite3.Connection,
    *,
    source_pk: int,
    method_id: int,
    created_at: str | None = None,
    **fields: float | str | None,
) -> int:
    """Insert or update *only* the named columns of a rating; return its ``id``.

    Columns not passed keep their stored value on an existing rating (and stay
    ``NULL`` on a freshly inserted one).
    ``created_at`` is always (re)written and defaults to the current UTC time.
    The caller is responsible for committing.

    Args:
        source_pk: ``sources.id`` the rating belongs to.
        method_id: ``methods.method_id`` that produced the rating.
        created_at: ISO 8601 UTC timestamp; defaults to now.
        **fields: Any subset of :data:`RATING_COLUMNS`.

    Raises:
        ValueError: If a field is not a writable rating column.
    """
    unknown = set(fields) - set(RATING_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown rating column(s): {sorted(unknown)}")

    cols = [c for c in RATING_COLUMNS if c in fields]
    insert_cols = ", ".join(["source_pk", "method_id", *cols, "created_at"])
    placeholders = ", ".join("?" for _ in range(len(cols) + 3))
    set_clause = ", ".join(f"{c} = excluded.{c}" for c in (*cols, "created_at"))
    conn.execute(
        f"INSERT INTO ratings ({insert_cols}) VALUES ({placeholders}) "
        f"ON CONFLICT(source_pk, method_id) DO UPDATE SET {set_clause}",
        (
            source_pk,
            method_id,
            *(fields[c] for c in cols),
            created_at or _now(),
        ),
    )
    row = conn.execute(
        "SELECT id FROM ratings WHERE source_pk = ? AND method_id = ?",
        (source_pk, method_id),
    ).fetchone()
    return row[0]


type DimensionTarget = Literal["factuality", "bias"]


@dataclass(frozen=True, kw_only=True)
class RatingDimension:
    dimension: str
    title: str
    label: str | None
    rating: float | None
    confidence: float | None
    aggregated: bool
    reasoning: str | None
    details: Mapping[str, Any] = field(default_factory=dict)


def replace_rating_dimensions(
    conn: sqlite3.Connection,
    *,
    rating_id: int,
    target: DimensionTarget,
    dimensions: Sequence[RatingDimension],
) -> None:
    """Replace the *target* dimensions of rating *rating_id* with *dimensions*, in order.

    The other target's rows are kept, so a factuality run and a bias run can
    fill one rating. The caller is responsible for committing.
    """
    conn.execute(
        "DELETE FROM rating_dimensions WHERE rating_id = ? AND target = ?",
        (rating_id, target),
    )
    conn.executemany(
        "INSERT INTO rating_dimensions (rating_id, target, dimension, title, position, "
        "label, rating, confidence, aggregated, reasoning, details) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                rating_id,
                target,
                d.dimension,
                d.title,
                position,
                d.label,
                d.rating,
                d.confidence,
                int(d.aggregated),
                d.reasoning,
                json.dumps(dict(d.details), ensure_ascii=False) if d.details else None,
            )
            for position, d in enumerate(dimensions)
        ],
    )


def upsert_factuality_rating(
    conn: sqlite3.Connection,
    *,
    source_pk: int,
    method_id: int,
    created_at: str | None = None,
    **fields: float | str | None,
) -> int:
    """Insert or replace a method's factuality rating of a source; return its ``id``.

    Every column is rewritten, a field not passed as ``NULL``. The caller is
    responsible for committing.

    Args:
        source_pk: ``sources.id`` the rating belongs to.
        method_id: ``methods.method_id`` that produced the rating.
        created_at: ISO 8601 UTC timestamp; defaults to now.
        **fields: Any subset of :data:`FACTUALITY_RATING_FIELDS`.

    Raises:
        ValueError: If a field is not a ``factuality_ratings`` column.
    """
    return FACTUALITY_RATINGS.upsert(
        conn,
        source_pk=source_pk,
        method_id=method_id,
        created_at=created_at,
        **fields,
    )


def store_factuality_rating(
    conn: sqlite3.Connection,
    *,
    method_id: int,
    fields: Mapping[str, Any],
    source_url: str | None = None,
    source_pk: int | None = None,
    dimensions: Mapping[str, Mapping[str, Any]] | None = None,
    created_at: str | None = None,
) -> int:
    """Store a factuality method's prediction for a source; return its ``factuality_ratings.id``.

    The prediction is also filed in ``ratings`` (``factual_reporting`` =
    ``factuality_score``) and ``rating_dimensions``, which the UI and the URL
    recogniser read. The caller is responsible for committing.

    Args:
        method_id: ``methods.method_id`` that produced the prediction.
        fields: The prediction, keyed by :data:`FACTUALITY_RATING_FIELDS`.
        source_url: The rated source, created when unknown; ignored when
            *source_pk* is given.
        source_pk: The rated source's ``sources.id``.
        dimensions: Per :data:`FACTUALITY_DIMENSIONS` key, what the sub-agent
            gave besides its rating: its nominal ``label`` and any further
            entries (e.g. ``telemetry``), which go into the row's ``details``.
        created_at: ISO 8601 UTC timestamp; defaults to now.

    Raises:
        ValueError: If neither *source_url* nor *source_pk* is given.
    """
    return FACTUALITY_RATINGS.store(
        conn,
        method_id=method_id,
        fields=fields,
        source_url=source_url,
        source_pk=source_pk,
        dimensions=dimensions,
        created_at=created_at,
    )


def upsert_bias_rating(
    conn: sqlite3.Connection,
    *,
    source_pk: int,
    method_id: int,
    created_at: str | None = None,
    **fields: float | str | None,
) -> int:
    """Insert or replace a method's bias rating of a source; return its ``id``.

    Every column is rewritten, a field not passed as ``NULL``. The caller is
    responsible for committing.

    Args:
        source_pk: ``sources.id`` the rating belongs to.
        method_id: ``methods.method_id`` that produced the rating.
        created_at: ISO 8601 UTC timestamp; defaults to now.
        **fields: Any subset of :data:`BIAS_RATING_FIELDS`.

    Raises:
        ValueError: If a field is not a ``bias_ratings`` column.
    """
    return BIAS_RATINGS.upsert(
        conn,
        source_pk=source_pk,
        method_id=method_id,
        created_at=created_at,
        **fields,
    )


def store_bias_rating(
    conn: sqlite3.Connection,
    *,
    method_id: int,
    fields: Mapping[str, Any],
    source_url: str | None = None,
    source_pk: int | None = None,
    dimensions: Mapping[str, Mapping[str, Any]] | None = None,
    created_at: str | None = None,
) -> int:
    """Store a bias method's prediction for a source; return its ``bias_ratings.id``.

    The prediction is also filed in ``ratings`` (``bias`` = ``bias_score``, the
    other targets untouched) and ``rating_dimensions``, which the UI and the URL
    recogniser read. The caller is responsible for committing.

    Args:
        method_id: ``methods.method_id`` that produced the prediction.
        fields: The prediction, keyed by :data:`BIAS_RATING_FIELDS`.
        source_url: The rated source, created when unknown; ignored when
            *source_pk* is given.
        source_pk: The rated source's ``sources.id``.
        dimensions: Per :data:`BIAS_RATING_DIMENSIONS` key, what the sub-agent
            gave besides its rating: its nominal ``label`` and any further
            entries (e.g. ``telemetry``), which go into the row's ``details``.
        created_at: ISO 8601 UTC timestamp; defaults to now.

    Raises:
        ValueError: If neither *source_url* nor *source_pk* is given.
    """
    return BIAS_RATINGS.store(
        conn,
        method_id=method_id,
        fields=fields,
        source_url=source_url,
        source_pk=source_pk,
        dimensions=dimensions,
        created_at=created_at,
    )
