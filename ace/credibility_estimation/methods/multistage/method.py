from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, Protocol

import joblib
import numpy as np
import pandas as pd

from ace.credibility_estimation.logging import AgentLogger
from ace.credibility_estimation.methods.base import RatingMethod
from ace.credibility_estimation.methods.models import (
    Bias,
    DimensionRating,
    Factuality,
)
from ace.credibility_estimation.methods.multistage.stages.full_stage import FullStage
from ace.credibility_estimation.providers.base import LLMProvider
from ace.credibility_estimation.telemetry import Telemetry
from ace.env import REPO_ROOT


class ScoreModel(Protocol):
    """A trained regression: the ratings' feature frame to the target's full scale."""

    def full_scale(self, X: pd.DataFrame) -> np.ndarray: ...


class MultistageMethod[N: (Factuality, Bias), R: DimensionRating](RatingMethod):
    """Rates a source with the sub-agents of :attr:`STAGE`.

    The rating's score comes from the regression model the method is built with
    (trained by the target's ``scripts/train_*_model.py``), else from the mean of
    :attr:`AGGREGATED`.
    """

    STAGE: ClassVar[type[FullStage]]
    RATING: ClassVar[type[DimensionRating]]
    DIMENSIONS: ClassVar[dict[str, str]]
    FEATURES: ClassVar[dict[str, str]]
    AGGREGATED: ClassVar[tuple[str, ...]]
    FEATURE_PREFIX: ClassVar[str]

    def __init__(
        self,
        provider: LLMProvider,
        logger: AgentLogger | None = None,
        max_iterations: int | None = None,
        model: str | Path | None = None,
    ) -> None:
        self.provider = provider
        self.logger = logger
        self.max_iterations = max_iterations
        self.model = self._load_model(path=model) if model else None
        self.regression = Path(model).stem if model else None

    @classmethod
    def build(
        cls,
        provider: LLMProvider,
        logger: AgentLogger | None = None,
        max_iterations: int | None = None,
        model: str | Path | None = None,
    ) -> MultistageMethod:
        return cls(
            provider=provider,
            logger=logger,
            max_iterations=max_iterations,
            model=model,
        )

    @property
    def name(self) -> str:
        """The base name, then the regression's file name when the score comes from one.

        Ratings scored by different regressions are thus kept apart in the
        ``methods`` table.
        """
        return f"{super().name}_{self.regression}" if self.regression else super().name

    async def run(self, url: str) -> tuple[R, Telemetry]:
        result, telemetry = await self.stage().run(url)
        return self.rate(result=result), telemetry

    def stage(self) -> FullStage[N]:
        return self.STAGE(
            provider=self.provider,
            logger=self.logger,
            max_iterations=self.max_iterations,
        )

    def rate(self, result: N) -> R:
        return self._add_prediction(rating=self._flatten(result=result))

    @classmethod
    def _flatten(cls, result: N) -> R:
        return cls.RATING(**cls._dimension_fields(result=result))

    @classmethod
    def _dimension_fields(cls, result: N) -> dict[str, Any]:
        scores = result.dimension_scores
        dimensions = {}
        for key, dimension in cls.DIMENSIONS.items():
            dimensions |= {
                f"{dimension}_rating": result.dimension_ratings[key],
                f"{dimension}_confidence": result.dimension_confidences[key],
                f"{dimension}_explanation": (
                    scores[key].reasoning if key in scores else cls.STAGE.UNRATED
                )
                or None,
            }
        return dimensions

    @staticmethod
    def _load_model(path: str | Path) -> ScoreModel:
        path = Path(path)
        return joblib.load(path if path.is_absolute() else REPO_ROOT / path)

    def _add_prediction(self, rating: R) -> R:
        ratings = rating.ratings
        if self.model is None:
            aggregated = [ratings[name] for name in self.AGGREGATED]
            return replace(rating, **{rating.SCORE: sum(aggregated) / len(aggregated)})
        return replace(
            rating,
            **{rating.SCORE: float(self.model.full_scale(self._features(rating))[0])},
        )

    @classmethod
    def _features(cls, rating: R) -> pd.DataFrame:
        row = {}
        for name, feature in cls.FEATURES.items():
            row[feature] = getattr(rating, f"{name}_rating")
            row[f"cf_{feature.removeprefix(cls.FEATURE_PREFIX)}"] = (
                getattr(rating, f"{name}_confidence") or 0.0
            )
        return pd.DataFrame([row])
