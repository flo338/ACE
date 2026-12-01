from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ace.credibility_estimation.methods.models import CONFIDENCE_SCORES
from ace.credibility_estimation.methods.multistage.parsing import (
    confidence_level,
    float_field,
)


def _nominal(text: str) -> float | None:
    level = confidence_level(text)
    return None if level is None else CONFIDENCE_SCORES[level]


def _unit(text: str) -> float | None:
    value = float_field(text=text, label="Confidence")
    return None if value is None else min(1.0, max(0.0, value))


@dataclass(frozen=True)
class ConfidenceScale:
    """How one experiment asks for, and reads back, a sub-agent's confidence.

    Attributes:
        name: Registry key, and what a run config names.
        schema_hint: What the prompt's ``**Confidence:**`` schema line offers.
        parse: Reads a sub-agent's final answer onto ``0..1``, or ``None`` when
            the field is absent or carries no confidence.
    """

    name: str
    schema_hint: str
    parse: Callable[[str], float | None]


THREE_POINT = ConfidenceScale(
    name="3point",
    schema_hint="<low|medium|high>",
    parse=_nominal,
)
FIVE_POINT = ConfidenceScale(
    name="5point",
    schema_hint="<very-low|low|medium|high|very-high>",
    parse=_nominal,
)
UNIT = ConfidenceScale(
    name="unit",
    schema_hint="<Number in [0.00 - 1.00]>",
    parse=_unit,
)

CONFIDENCE_SCALES: dict[str, ConfidenceScale] = {
    scale.name: scale for scale in (THREE_POINT, FIVE_POINT, UNIT)
}

_override: ConfidenceScale | None = None


def use(name: str) -> ConfidenceScale:
    """Make every stage report on the named scale for the rest of this process.

    Args:
        name: A key of :data:`CONFIDENCE_SCALES`.

    Returns:
        The selected scale.

    Raises:
        KeyError: If *name* names no scale, listing the ones that exist.
    """
    global _override
    if name not in CONFIDENCE_SCALES:
        raise KeyError(
            f"unknown confidence scale {name!r}; "
            f"expected one of {sorted(CONFIDENCE_SCALES)}"
        )
    _override = CONFIDENCE_SCALES[name]
    return _override


def active(default: ConfidenceScale) -> ConfidenceScale:
    return default if _override is None else _override
