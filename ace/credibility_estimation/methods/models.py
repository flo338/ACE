from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field, fields
from enum import StrEnum, auto, nonmember
from typing import TYPE_CHECKING, Any, ClassVar, Mapping, Self

if TYPE_CHECKING:
    from ace.scoring.types import Binning


class ConfidenceLevel(StrEnum):
    VERY_LOW = auto()
    LOW = auto()
    MEDIUM = auto()
    HIGH = auto()
    VERY_HIGH = auto()


CONFIDENCE_SCORES: Mapping[str, float] = {
    ConfidenceLevel.VERY_LOW.value: 0.0,
    ConfidenceLevel.LOW.value: 0.25,
    ConfidenceLevel.MEDIUM.value: 0.5,
    ConfidenceLevel.HIGH.value: 0.75,
    ConfidenceLevel.VERY_HIGH.value: 1.0,
}


@dataclass(frozen=True)
class Confidence:
    """Dataclass capturing the confidence of an agent.

    ``score`` is the confidence on the shared ``0..1`` axis whatever scale the
    stage asked for: a nominal level is put through :data:`CONFIDENCE_SCORES`
    when it is parsed, a unit-scale answer already is a number. ``None`` means
    the agent reported none at all, which counts as abstention.
    """

    score: float | None
    reasoning: str

    @property
    def numeric_score(self) -> float:
        """The confidence as a number, a missing answer counting as ``0.0``."""
        return 0.0 if self.score is None else self.score

    @property
    def is_abstention(self) -> bool:
        return self.numeric_score <= 0.0


class Factuality3Bin(StrEnum):
    HIGH = auto()
    MIXED = auto()
    LOW = auto()


class Factuality6Bin(StrEnum):
    VERY_HIGH = auto()
    HIGH = auto()
    MOSTLY_FACTUAL = auto()
    MIXED = auto()
    LOW = auto()
    VERY_LOW = auto()


type FactualityLevel = Factuality3Bin | Factuality6Bin


class Bias3Bin(StrEnum):
    LEFT = auto()
    CENTER = auto()
    RIGHT = auto()


class Bias5Bin(StrEnum):
    LEFT = auto()
    LEFT_CENTER = auto()
    CENTER = auto()
    RIGHT_CENTER = auto()
    RIGHT = auto()


class Bias7Bin(StrEnum):
    VERY_LEFT = auto()
    LEFT = auto()
    LEFT_CENTER = auto()
    CENTER = auto()
    RIGHT_CENTER = auto()
    RIGHT = auto()
    VERY_RIGHT = auto()


type BiasLevel = Bias3Bin | Bias5Bin | Bias7Bin


class CredibilityLevel(StrEnum):
    HIGH = auto()
    MEDIUM = auto()
    LOW = auto()


class RatingBand(StrEnum):
    """One nominal label per band of a rating on ``0..10``.

    Members are declared in rating order, one per band, and the band width
    follows from how many there are: five members are five bands of two. The
    bands are read half-open -- ``[0, 2)``, ``[2, 4)``, ... -- with the last
    one absorbing the scale's end, so a boundary rating such as ``2`` lands in
    the band it opens, and ``10`` lands in the last band rather than past it.
    """

    RATING_MAX = nonmember(10)

    @classmethod
    def from_rating(cls, rating: float) -> RatingBand:
        """The band a rating falls in, clamped to the scale.

        Args:
            rating: The agent's rating on ``0..10``; decimals are fine.

        Returns:
            The member whose band holds *rating*.
        """
        width = cls.RATING_MAX // len(cls)
        index = int(min(max(rating, 0) // width, len(cls) - 1))
        return list(cls)[index]


@dataclass(frozen=True)
class Score[E: StrEnum](ABC):
    score: E
    reasoning: str
    confidence: Confidence


@dataclass(frozen=True, kw_only=True)
class NumericScore(ABC):
    """Base for a numeric sub-score a method produces on the full MBFC scale."""

    score: float | None
    reasoning: str = ""
    confidence: Confidence | None = None


@dataclass(frozen=True, kw_only=True)
class Factuality(NumericScore):
    url: str | None = None
    domain: str | None = None
    dimension_scores: dict[str, Any] = field(default_factory=dict)
    dimension_ratings: dict[str, float] = field(default_factory=dict)
    dimension_confidences: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Bias(NumericScore):
    url: str | None = None
    domain: str | None = None
    dimension_scores: dict[str, Any] = field(default_factory=dict)
    dimension_ratings: dict[str, float] = field(default_factory=dict)
    dimension_confidences: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Credibility(NumericScore):
    factuality: Factuality
    bias: Bias
    country: str | None = None
    media_type: str | None = None
    source_name: str | None = None
    meta: str | None = None


@dataclass(frozen=True, kw_only=True)
class DimensionRating:
    """What a method predicts for one source on one target: a rating per dimension and a score.

    A subclass declares ``<dimension>_rating``, ``<dimension>_confidence`` and
    ``<dimension>_explanation`` for every entry of :attr:`DIMENSIONS`, and the
    field :attr:`SCORE` names. Fields a method does not produce stay ``None``;
    confidences are on the shared ``0..1`` axis.
    """

    DIMENSIONS: ClassVar[tuple[str, ...]]
    SCORE: ClassVar[str]

    @property
    def ratings(self) -> dict[str, float | None]:
        return {name: getattr(self, f"{name}_rating") for name in self.DIMENSIONS}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Self:
        names = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in d.items() if key in names})


@dataclass(frozen=True, kw_only=True)
class FactualityRating(DimensionRating):
    """What a factuality method predicts for one source.

    Ratings are on the full factuality scale (``0..10``, lower is more factual).
    """

    DIMENSIONS: ClassVar[tuple[str, ...]] = (
        "transparency",
        "failed_fact_checks",
        "reputation",
        "sourcing_quality",
        "headlines_quality",
    )
    SCORE: ClassVar[str] = "factuality_score"

    name: str | None = None
    ownership: str | None = None
    funding: str | None = None
    authors: str | None = None
    mission: str | None = None
    media_type: str | None = None
    country: str | None = None
    facebook_handle: str | None = None
    instagram_handle: str | None = None
    twitter_handle: str | None = None
    tiktok_handle: str | None = None
    transparency_rating: float | None = None
    transparency_confidence: float | None = None
    transparency_explanation: str | None = None
    failed_fact_checks_rating: float | None = None
    failed_fact_checks_confidence: float | None = None
    failed_fact_checks_explanation: str | None = None
    reputation_rating: float | None = None
    reputation_confidence: float | None = None
    reputation_explanation: str | None = None
    sourcing_quality_rating: float | None = None
    sourcing_quality_confidence: float | None = None
    sourcing_quality_explanation: str | None = None
    headlines_quality_rating: float | None = None
    headlines_quality_confidence: float | None = None
    headlines_quality_explanation: str | None = None
    factuality_score: float | None = None


@dataclass(frozen=True, kw_only=True)
class BiasRating(DimensionRating):
    """What a bias method predicts for one source.

    Ratings are on the full bias scale (``-10..10``, negative is left).
    """

    DIMENSIONS: ClassVar[tuple[str, ...]] = (
        "economic_system",
        "liberalism_vs_conservatism",
        "news_reporting_balance",
        "editorial_bias",
        "reputation",
    )
    SCORE: ClassVar[str] = "bias_score"

    economic_system_rating: float | None = None
    economic_system_confidence: float | None = None
    economic_system_explanation: str | None = None
    liberalism_vs_conservatism_rating: float | None = None
    liberalism_vs_conservatism_confidence: float | None = None
    liberalism_vs_conservatism_explanation: str | None = None
    news_reporting_balance_rating: float | None = None
    news_reporting_balance_confidence: float | None = None
    news_reporting_balance_explanation: str | None = None
    editorial_bias_rating: float | None = None
    editorial_bias_confidence: float | None = None
    editorial_bias_explanation: str | None = None
    reputation_rating: float | None = None
    reputation_confidence: float | None = None
    reputation_explanation: str | None = None
    bias_score: float | None = None


@dataclass(frozen=True, kw_only=True)
class BinnedFactuality:
    score: FactualityLevel | None
    binning: Binning | None = None


@dataclass(frozen=True, kw_only=True)
class BinnedBias:
    score: BiasLevel | None
    binning: Binning | None = None


@dataclass(frozen=True, kw_only=True)
class BinnedCredibility:
    score: CredibilityLevel | None
    factuality: BinnedFactuality
    bias: BinnedBias


def _to_float(raw: Any) -> float | None:
    return (
        float(raw)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool)
        else None
    )


def confidence_score(raw: Any) -> float | None:
    """Coerce a serialized confidence onto the shared ``0..1`` axis.

    Args:
        raw: The serialized confidence: a number, a level name, or ``None``.

    Returns:
        The confidence in ``0..1``, or ``None`` when absent or unrecognised.
    """
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in CONFIDENCE_SCORES:
            return CONFIDENCE_SCORES[text]
        try:
            return float(text)
        except ValueError:
            return None
    return _to_float(raw)


def _confidence_from_dict(d: Mapping[str, Any] | None) -> Confidence | None:
    if not d:
        return None
    return Confidence(
        score=confidence_score(d.get("score")), reasoning=d.get("reasoning") or ""
    )


def _dimension_ratings(d: Mapping[str, Any]) -> dict[str, float]:
    return {
        name: rating
        for name, raw in (d.get("dimension_ratings") or {}).items()
        if (rating := _to_float(raw)) is not None
    }


def _dimension_confidences(d: Mapping[str, Any]) -> dict[str, float]:
    return {
        name: value
        for name, raw in (d.get("dimension_confidences") or {}).items()
        if (value := confidence_score(raw)) is not None
    }


def credibility_from_dict(d: Mapping[str, Any]) -> Credibility:
    """Rebuild a numeric :class:`Credibility` from a serialized item.

    ``dimension_scores`` stay in their serialized form, so a rebuilt item
    serializes back to what was read.

    Args:
        d: The serialized ``credibility`` mapping from a run bundle.

    Returns:
        The reconstructed :class:`Credibility` with float scores.
    """
    fact = d.get("factuality") or {}
    bias = d.get("bias") or {}
    return Credibility(
        score=_to_float(d.get("score")),
        reasoning=d.get("reasoning") or "",
        confidence=_confidence_from_dict(d.get("confidence")),
        factuality=Factuality(
            score=_to_float(fact.get("score")),
            reasoning=fact.get("reasoning") or "",
            confidence=_confidence_from_dict(fact.get("confidence")),
            url=fact.get("url"),
            domain=fact.get("domain"),
            dimension_scores=dict(fact.get("dimension_scores") or {}),
            dimension_ratings=_dimension_ratings(fact),
            dimension_confidences=_dimension_confidences(fact),
        ),
        bias=Bias(
            score=_to_float(bias.get("score")),
            reasoning=bias.get("reasoning") or "",
            confidence=_confidence_from_dict(bias.get("confidence")),
            url=bias.get("url"),
            domain=bias.get("domain"),
            dimension_scores=dict(bias.get("dimension_scores") or {}),
            dimension_ratings=_dimension_ratings(bias),
            dimension_confidences=_dimension_confidences(bias),
        ),
        country=d.get("country"),
        media_type=d.get("media_type"),
        source_name=d.get("source_name"),
        meta=d.get("meta"),
    )
