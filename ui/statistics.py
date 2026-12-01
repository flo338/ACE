from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import floor, log10

import numpy as np
from scipy.stats import gaussian_kde

from ui.catalog import Target

UNKNOWN = "Unknown"
COMPARISONS: dict[str, str] = {
    "": "Nothing",
    "media_type": "Media type",
    "country": "Country",
}
MAX_SERIES = 4
TOP_COUNTRIES = 12


@dataclass(frozen=True, kw_only=True)
class Observation:
    score: float
    method_id: int
    method: str
    model: str
    country: str
    media_type: str
    label: StrEnum | None
    ratings: dict[str, float | None]
    confidences: dict[str, float | None]
    source_pk: int


@dataclass(frozen=True, kw_only=True)
class StatisticsQuery:
    target: Target
    method_id: int | None = None
    country: str = ""
    media_type: str = ""
    label: str = ""
    compare: str = ""

    @classmethod
    def parse(
        cls,
        *,
        target: Target,
        method: str,
        country: str,
        media_type: str,
        label: str,
        compare: str,
    ) -> StatisticsQuery:
        return cls(
            target=target,
            method_id=int(method) if method.isdigit() else None,
            country=country.strip(),
            media_type=media_type.strip(),
            label=label if label in target.levels else "",
            compare=compare if compare in COMPARISONS else "",
        )

    @property
    def filtered(self) -> bool:
        return bool(self.method_id or self.country or self.media_type or self.label)

    def keeps(self, observation: Observation) -> bool:
        return (
            (self.method_id is None or observation.method_id == self.method_id)
            and (not self.country or observation.country == self.country)
            and (not self.media_type or observation.media_type == self.media_type)
            and (not self.label or observation.label == self.label)
        )


@dataclass(frozen=True, kw_only=True)
class Count:
    name: str
    n: int
    share: float
    detail: str = ""


@dataclass(frozen=True, kw_only=True)
class ScoreStats:
    name: str
    n: int
    mean: float | None
    median: float | None
    sd: float | None
    q1: float | None
    q3: float | None

    @classmethod
    def of(cls, *, name: str, scores: Sequence[float]) -> ScoreStats:
        values = np.asarray(scores, dtype=float)
        if not len(values):
            return cls(
                name=name, n=0, mean=None, median=None, sd=None, q1=None, q3=None
            )
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        return cls(
            name=name,
            n=len(values),
            mean=float(values.mean()),
            median=float(median),
            sd=float(values.std(ddof=1)) if len(values) > 1 else None,
            q1=float(q1),
            q3=float(q3),
        )


@dataclass(frozen=True, kw_only=True)
class DimensionStats:
    title: str
    n: int
    mean: float | None
    sd: float | None
    mean_confidence: float | None


@dataclass(frozen=True, kw_only=True)
class Band:
    x0: float
    x1: float
    label: StrEnum
    shaded: bool

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def middle(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass(frozen=True, kw_only=True)
class Curve:
    name: str
    n: int
    slot: int
    line: str
    area: str


@dataclass(frozen=True, kw_only=True)
class HoverStrip:
    x: float
    width: float
    line_x: float
    title: str


class DensityChart:
    WIDTH = 720
    HEIGHT = 300
    LEFT, RIGHT, TOP, BOTTOM = 48, 16, 30, 42
    POINTS = 241
    STRIPS = 60

    def __init__(self, *, target: Target, groups: dict[str, tuple[int, np.ndarray]]):
        self.target = target
        self.low, self.high = target.scale_range
        self.grid = np.linspace(self.low, self.high, self.POINTS)
        self.densities = {
            name: (slot, len(scores), self._density(scores))
            for name, (slot, scores) in groups.items()
            if len(np.unique(scores)) > 1
        }
        self.skipped = [name for name in groups if name not in self.densities]
        peak = max((d.max() for _, _, d in self.densities.values()), default=0.0)
        self.y_ticks_values = _nice_ticks(high=peak)
        self.y_max = self.y_ticks_values[-1] if self.y_ticks_values else 1.0

    @property
    def plot_bottom(self) -> float:
        return self.HEIGHT - self.BOTTOM

    @property
    def plot_right(self) -> float:
        return self.WIDTH - self.RIGHT

    def x(self, value: float) -> float:
        span = self.plot_right - self.LEFT
        return self.LEFT + (value - self.low) / (self.high - self.low) * span

    def y(self, value: float) -> float:
        return self.plot_bottom - value / self.y_max * (self.plot_bottom - self.TOP)

    @property
    def curves(self) -> list[Curve]:
        curves = []
        for name, (slot, n, density) in self.densities.items():
            points = " L ".join(
                f"{self.x(x):.1f},{self.y(d):.1f}" for x, d in zip(self.grid, density)
            )
            baseline = f"{self.x(self.high):.1f},{self.plot_bottom:.1f} L {self.x(self.low):.1f},{self.plot_bottom:.1f}"
            curves.append(
                Curve(
                    name=name,
                    n=n,
                    slot=slot,
                    line=f"M {points}",
                    area=f"M {points} L {baseline} Z",
                )
            )
        return curves

    @property
    def x_ticks(self) -> list[tuple[float, str]]:
        step = 1 if self.high - self.low <= 10 else 2
        values = np.arange(self.low, self.high + step / 2, step)
        return [(self.x(v), f"{v:g}") for v in values]

    @property
    def y_ticks(self) -> list[tuple[float, str]]:
        return [(self.y(v), f"{v:g}") for v in self.y_ticks_values]

    @property
    def bands(self) -> list[Band]:
        fine = np.linspace(self.low, self.high, 2001)
        labels = [self.target.label(float(v)) for v in fine]
        bands, start = [], 0
        for i in range(1, len(fine) + 1):
            if i == len(fine) or labels[i] != labels[start]:
                if fine[i - 1] - fine[start] >= (self.high - self.low) / 100:
                    bands.append(
                        (fine[start], fine[min(i, len(fine) - 1)], labels[start])
                    )
                start = i
        return [
            Band(x0=self.x(a), x1=self.x(b), label=label, shaded=index % 2 == 1)
            for index, (a, b, label) in enumerate(bands)
        ]

    @property
    def strips(self) -> list[HoverStrip]:
        width = (self.plot_right - self.LEFT) / self.STRIPS
        strips = []
        for i in range(self.STRIPS):
            left = self.LEFT + i * width
            middle = self.low + (i + 0.5) / self.STRIPS * (self.high - self.low)
            index = int(np.abs(self.grid - middle).argmin())
            readout = "\n".join(
                f"{name}: {density[index]:.3f}"
                for name, (_, _, density) in self.densities.items()
            )
            strips.append(
                HoverStrip(
                    x=left,
                    width=width,
                    line_x=self.x(middle),
                    title=f"Score {middle:.2f}\n{readout}",
                )
            )
        return strips

    def _density(self, scores: np.ndarray) -> np.ndarray:
        kde = gaussian_kde(scores)
        return (
            kde(self.grid)
            + kde(2 * self.low - self.grid)
            + kde(2 * self.high - self.grid)
        )


class Statistics:
    def __init__(
        self,
        *,
        query: StatisticsQuery,
        observations: Sequence[Observation],
        dimensions: dict[str, str],
    ) -> None:
        self.query = query
        self.all = list(observations)
        self.rows = [o for o in self.all if query.keeps(o)]
        self.dimension_titles = dimensions
        self.scores = np.array([o.score for o in self.rows], dtype=float)

    @property
    def empty(self) -> bool:
        return not self.rows

    @property
    def country_options(self) -> list[tuple[str, int]]:
        return Counter(o.country for o in self.all).most_common()

    @property
    def media_type_options(self) -> list[tuple[str, int]]:
        return Counter(o.media_type for o in self.all).most_common()

    @property
    def summary(self) -> ScoreStats:
        return ScoreStats.of(name="All ratings", scores=self.scores)

    @property
    def sources(self) -> int:
        return len({o.source_pk for o in self.rows})

    @property
    def countries(self) -> int:
        return len({o.country for o in self.rows if o.country != UNKNOWN})

    @property
    def mean_confidence(self) -> float | None:
        values = [c for o in self.rows for c in o.confidences.values() if c is not None]
        return float(np.mean(values)) if values else None

    @property
    def labels(self) -> list[Count]:
        counts = Counter(o.label for o in self.rows)
        return [
            self._count(name=str(level), n=counts.get(level, 0))
            for level in self.query.target.levels
        ]

    @property
    def models(self) -> list[Count]:
        counts = Counter((o.model, o.method) for o in self.rows)
        return [
            self._count(name=model, n=n, detail=method)
            for (model, method), n in counts.most_common()
        ]

    @property
    def media_types(self) -> list[Count]:
        return self._ranked(key=lambda o: o.media_type)

    @property
    def country_counts(self) -> list[Count]:
        ranked = self._ranked(key=lambda o: o.country)
        top, rest = ranked[:TOP_COUNTRIES], ranked[TOP_COUNTRIES:]
        if rest:
            top.append(
                self._count(
                    name=f"Other ({len(rest)} countries)", n=sum(c.n for c in rest)
                )
            )
        return top

    @property
    def by_country(self) -> list[ScoreStats]:
        return self._grouped(key=lambda o: o.country, limit=15)

    @property
    def by_media_type(self) -> list[ScoreStats]:
        return self._grouped(key=lambda o: o.media_type)

    @property
    def dimensions(self) -> list[DimensionStats]:
        stats = []
        for key, title in self.dimension_titles.items():
            rated = [o for o in self.rows if o.ratings.get(key) is not None]
            ratings = np.array([o.ratings[key] for o in rated], dtype=float)
            confidences = [
                o.confidences[key] for o in rated if o.confidences[key] is not None
            ]
            stats.append(
                DimensionStats(
                    title=title,
                    n=len(rated),
                    mean=float(ratings.mean()) if len(rated) else None,
                    sd=float(ratings.std(ddof=1)) if len(rated) > 1 else None,
                    mean_confidence=float(np.mean(confidences))
                    if confidences
                    else None,
                )
            )
        return stats

    @property
    def density(self) -> DensityChart:
        return DensityChart(target=self.query.target, groups=self._density_groups())

    @property
    def density_stats(self) -> list[ScoreStats]:
        return [
            ScoreStats.of(name=name, scores=scores)
            for name, (_, scores) in self._density_groups().items()
        ]

    def _density_groups(self) -> dict[str, tuple[int, np.ndarray]]:
        key = self._comparison_key()
        if key is None:
            return {"All ratings": (1, self.scores)}
        overall = [name for name, _ in Counter(map(key, self.all)).most_common()]
        slots = {name: i + 1 for i, name in enumerate(overall[:MAX_SERIES])}
        groups: dict[str, list[float]] = {}
        for o in self.rows:
            if key(o) in slots:
                groups.setdefault(key(o), []).append(o.score)
        return {
            name: (slots[name], np.array(groups[name]))
            for name in sorted(groups, key=slots.get)
        }

    def _comparison_key(self) -> Callable[[Observation], str] | None:
        return {
            "media_type": lambda o: o.media_type,
            "country": lambda o: o.country,
        }.get(self.query.compare)

    def _count(self, *, name: str, n: int, detail: str = "") -> Count:
        return Count(name=name, n=n, share=n / len(self.rows), detail=detail)

    def _ranked(self, *, key: Callable[[Observation], str]) -> list[Count]:
        return [
            self._count(name=name, n=n)
            for name, n in Counter(map(key, self.rows)).most_common()
        ]

    def _grouped(
        self, *, key: Callable[[Observation], str], limit: int | None = None
    ) -> list[ScoreStats]:
        groups: dict[str, list[float]] = {}
        for o in self.rows:
            groups.setdefault(key(o), []).append(o.score)
        ranked = sorted(groups.items(), key=lambda item: -len(item[1]))[:limit]
        return [ScoreStats.of(name=name, scores=scores) for name, scores in ranked]


def _nice_ticks(*, high: float, count: int = 4) -> list[float]:
    if high <= 0:
        return []
    raw = high / count
    magnitude = 10 ** floor(log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    top = step * np.ceil(high / step)
    return [round(float(v), 10) for v in np.arange(0, top + step / 2, step)]
