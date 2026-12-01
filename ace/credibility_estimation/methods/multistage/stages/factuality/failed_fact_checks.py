from __future__ import annotations

from dataclasses import dataclass
from enum import auto
from typing import ClassVar

from ace.credibility_estimation.agent import Agent
from ace.credibility_estimation.logging import AgentLogger
from ace.credibility_estimation.methods.multistage.confidence import THREE_POINT
from ace.credibility_estimation.methods.multistage.stages.base_stage import BaseStage
from ace.credibility_estimation.methods.models import RatingBand, Score
from ace.credibility_estimation.methods.multistage.parsing import (
    field_value,
    float_field,
)
from ace.credibility_estimation.pricing import pricing_for
from ace.credibility_estimation.providers.base import LLMProvider
from ace.credibility_estimation.telemetry import Telemetry
from ace.credibility_estimation.tools.url_fetch import UrlFetchTool
from ace.credibility_estimation.tools.web_search import WebSearchTool


class FailedFactChecksEnum(RatingBand):
    CONSISTENTLY_FACTUAL = auto()
    GENERALLY_RELIABLE = auto()
    MIXED_RELIABILITY = auto()
    MOSTLY_UNRELIABLE = auto()
    CONSISTENTLY_UNRELIABLE = auto()


@dataclass(frozen=True)
class FailedFactChecks(Score):
    score: FailedFactChecksEnum
    rating: float


class FailedFactChecksWebStage(BaseStage):
    name = "failed_fact_checks_web_stage"
    CONFIDENCE_SCALE = THREE_POINT
    SYSTEM_PROMPT: ClassVar[str] = "agent_failed_factchecks_web_system"

    MAX_ITERATIONS = 10
    EXCLUDE_DOMAINS: list[str] = ["mediabiasfactcheck.com"]

    def __init__(
        self,
        provider: LLMProvider,
        logger: AgentLogger | None = None,
        max_iterations: int | None = None,
    ) -> None:
        super().__init__(provider=provider, max_iterations=max_iterations)
        self.system_prompt = self.render_system_prompt(self.SYSTEM_PROMPT)
        self.agent = self._build_agent(logger)

    async def run(self, url: str) -> tuple[FailedFactChecks, Telemetry]:
        prompt = self.prompt_loader.render("agent_failed_factchecks_user", url=url)
        return await self.run_parsed(agent=self.agent, prompt=prompt, parse=self._parse)

    def _build_agent(self, logger: AgentLogger | None = None) -> Agent:
        return Agent(
            provider=self.provider,
            tools=[
                WebSearchTool(exclude_domains=self.EXCLUDE_DOMAINS),
                UrlFetchTool(exclude_domains=self.EXCLUDE_DOMAINS),
            ],
            logger=logger,
            max_iterations=self.max_iterations,
            system_prompt=self.system_prompt,
            pricing=pricing_for(self.provider.config.model),
        )

    @classmethod
    def _parse(cls, final_text: str | None) -> FailedFactChecks:
        text = final_text or ""

        rating = float_field(text=text, label="Failed fact checks rating")
        if rating is None:
            raise ValueError("Failed fact checks rating not found in the output.")
        rating = max(0.0, min(float(FailedFactChecksEnum.RATING_MAX), rating))

        return FailedFactChecks(
            score=FailedFactChecksEnum.from_rating(rating),
            rating=rating,
            reasoning=field_value(text=text, label="Final Explanation") or "",
            confidence=cls.parse_confidence(text),
        )

    @staticmethod
    def numeric_rating(score: FailedFactChecks) -> float:
        """Convert a score to a numeric rating for aggregation.

        Args:
            score: The score to convert.

        Returns:
            The agent's own rating on ``0..10``, decimals kept.
        """
        return score.rating
