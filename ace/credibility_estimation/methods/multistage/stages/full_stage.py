from __future__ import annotations

import asyncio
import logging
from typing import ClassVar

from ace.credibility_estimation.logging import AgentLogger
from ace.credibility_estimation.methods.models import (
    Bias,
    Confidence,
    Factuality,
    Score,
)
from ace.credibility_estimation.methods.multistage.stages.base_stage import (
    BaseStage,
    UnparsedAnswer,
)
from ace.credibility_estimation.providers.base import LLMProvider
from ace.credibility_estimation.telemetry import Telemetry


class FullStage[N: (Factuality, Bias)](BaseStage):
    """Stage orchestrating the sub-agents of one target.

    Not every dimension has to enter the score:
    :attr:`AGGREGATED_DIMENSIONS` names the ones whose mean is the stage's
    score, the rest are rated and recorded beside them. A sub-agent whose
    answer stays unparseable is logged and its dimension rated with confidence
    0 and the mean of the rated aggregated dimensions, so it leaves the mean
    unchanged.
    """

    STAGES: ClassVar[dict[str, type[BaseStage]]]
    LABELS: ClassVar[dict[str, str]]
    AGGREGATED_DIMENSIONS: ClassVar[tuple[str, ...]]
    CONFIDENCE_DIMENSION: ClassVar[str]
    RESULT: ClassVar[type[Factuality] | type[Bias]]
    UNRATED: ClassVar[str] = (
        "No rating could be extracted from the sub-agent's answer; rated with "
        "the mean of the rated aggregated dimensions."
    )

    def __init__(
        self,
        provider: LLMProvider,
        logger: AgentLogger | None = None,
        max_iterations: int | None = None,
    ) -> None:
        """Build the sub-stages once and reuse them across sources.

        Args:
            provider: The LLM provider each sub-agent runs on.
            logger: Per-run agent logger, when the caller wants a run log.
            max_iterations: Every sub-agent's tool-call budget; ``None`` keeps
                each sub-stage's own.
        """
        super().__init__(provider=provider, max_iterations=max_iterations)
        self.stages: dict[str, BaseStage] = {
            dimension: stage(
                provider=provider, logger=logger, max_iterations=max_iterations
            )
            for dimension, stage in self.STAGES.items()
        }

    async def run(self, url: str) -> tuple[N, Telemetry]:
        """Research and score one source URL.

        Args:
            url: The source URL to evaluate.

        Returns:
            The aggregated score on the target's MBFC scale and the merged
            telemetry of every sub-agent. ``dimension_scores`` holds the rated
            dimensions only.

        Raises:
            ValueError: If no aggregated dimension could be rated.
        """
        result, telemetries = await self.run_dimensions(url=url)
        return result, Telemetry.merge(records=list(telemetries.values()))

    async def run_dimensions(self, url: str) -> tuple[N, dict[str, Telemetry]]:
        """:meth:`run`, with each sub-agent's telemetry kept apart.

        Args:
            url: The source URL to evaluate.

        Returns:
            The aggregated score and the telemetry of every dimension's
            sub-agent, also of one whose answer stayed unparseable.

        Raises:
            ValueError: If no aggregated dimension could be rated.
        """
        results = await asyncio.gather(
            *(
                self._run_stage(dimension=dimension, url=url)
                for dimension in self.stages
            )
        )
        dimension_scores = {
            dimension: score
            for dimension, (score, _) in zip(self.stages, results, strict=True)
            if score is not None
        }
        telemetries = {
            dimension: record
            for dimension, (_, record) in zip(self.stages, results, strict=True)
        }

        ratings = {
            dimension: float(self.stages[dimension].numeric_rating(score))
            for dimension, score in dimension_scores.items()
        }
        aggregated = [
            ratings[name] for name in self.AGGREGATED_DIMENSIONS if name in ratings
        ]
        if not aggregated:
            raise ValueError("No aggregated dimension could be rated.")
        score = sum(aggregated) / len(aggregated)
        unrated = Confidence(score=0.0, reasoning=self.UNRATED)
        confidences = {
            dimension: answer.confidence
            for dimension, answer in dimension_scores.items()
        }
        reasonings = {
            dimension: answer.reasoning
            for dimension, answer in dimension_scores.items()
        }

        return self.RESULT(
            score=score,
            reasoning="\n".join(
                f"{self.LABELS[dimension]}: {reasonings.get(dimension, self.UNRATED)}"
                for dimension in self.stages
            ),
            confidence=confidences.get(self.CONFIDENCE_DIMENSION, unrated),
            dimension_scores=dimension_scores,
            dimension_ratings={
                dimension: ratings.get(dimension, score) for dimension in self.stages
            },
            dimension_confidences={
                dimension: confidences.get(dimension, unrated).numeric_score
                for dimension in self.stages
            },
        ), telemetries

    async def _run_stage(
        self, dimension: str, url: str
    ) -> tuple[Score | None, Telemetry]:
        try:
            return await self.stages[dimension].run(url)
        except UnparsedAnswer as exc:
            logging.getLogger(type(self).__module__).warning(
                "%s on %s: %s; rated with confidence 0", dimension, url, exc
            )
            return None, exc.telemetry

    @staticmethod
    def numeric_rating(score: Factuality | Bias) -> int:
        return -1
