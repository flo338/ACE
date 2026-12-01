from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Protocol, runtime_checkable

from ace.credibility_estimation.providers.base import LLMProvider
from ace.credibility_estimation.telemetry import Telemetry
from ace.credibility_estimation.methods.models import (
    BiasRating,
    Credibility,
    DimensionRating,
    FactualityRating,
)


@runtime_checkable
class Method(Protocol):
    async def run(
        self, url: str
    ) -> tuple[Credibility | DimensionRating, Telemetry]: ...


class RatingMethod(ABC):
    """A method predicting one target's :class:`DimensionRating` for a source.

    :attr:`name` is the method's row in the ``methods`` table: :attr:`NAME` with
    the backbone appended, so the same method on another model is its own method.
    """

    NAME: ClassVar[str]
    DESCRIPTION: ClassVar[str]
    provider: LLMProvider

    @property
    def name(self) -> str:
        return f"{self.NAME}_{self.provider.config.model}"

    @abstractmethod
    async def run(self, url: str) -> tuple[DimensionRating, Telemetry]: ...


class BaseFactualityMethod(RatingMethod):
    @abstractmethod
    async def run(self, url: str) -> tuple[FactualityRating, Telemetry]: ...


class BaseBiasMethod(RatingMethod):
    @abstractmethod
    async def run(self, url: str) -> tuple[BiasRating, Telemetry]: ...
