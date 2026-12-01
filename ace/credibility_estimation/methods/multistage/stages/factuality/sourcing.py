from __future__ import annotations

from enum import StrEnum, auto

from ace.credibility_estimation.agent import Agent
from ace.credibility_estimation.logging import AgentLogger
from ace.credibility_estimation.methods.multistage.confidence import THREE_POINT
from ace.credibility_estimation.methods.multistage.stages.base_stage import BaseStage
from ace.credibility_estimation.methods.models import Score
from ace.credibility_estimation.methods.multistage.parsing import (
    field_value,
    numeric_field,
)
from ace.credibility_estimation.pricing import pricing_for
from ace.credibility_estimation.providers.base import LLMProvider
from ace.credibility_estimation.telemetry import Telemetry
from ace.credibility_estimation.tools.url_fetch import UrlFetchTool
from ace.credibility_estimation.tools.web_search import WebSearchTool


class SourcingEnum(StrEnum):
    PERFECT = auto()
    ALMOST_PERFECT = auto()
    MOSTLY_CREDIBLE_SOURCING = auto()
    GENERALLY_CREDIBLE = auto()
    MIXED_TO_GENERALLY_CREDIBLE = auto()
    MIXED = auto()
    MODERATE_ISSUES = auto()
    LIMITED = auto()
    VERY_LIMITED = auto()
    MINIMAL = auto()
    NO_SOURCING = auto()


class Sourcing(Score):
    score: SourcingEnum


class SourcingStage(BaseStage):
    name = "sourcing_stage"
    CONFIDENCE_SCALE = THREE_POINT

    MAX_ITERATIONS = 10
    EXCLUDE_DOMAINS: list[str] = ["mediabiasfactcheck.com"]

    def __init__(
        self,
        provider: LLMProvider,
        logger: AgentLogger | None = None,
        max_iterations: int | None = None,
    ) -> None:
        super().__init__(provider=provider, max_iterations=max_iterations)
        self.system_prompt = self.render_system_prompt("agent_sourcing_system")
        self.agent = self._build_agent(logger)

    async def run(self, url: str) -> tuple[Sourcing, Telemetry]:
        prompt = self.prompt_loader.render("agent_sourcing_user", url=url)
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
    def _parse(cls, final_text: str | None) -> Sourcing:
        text = final_text or ""

        rating = numeric_field(text=text, label="Sourcing rating")
        if rating is None:
            raise ValueError("Sourcing rating not found in the output.")
        rating = max(0, min(10, rating))
        score = list(SourcingEnum)[rating]

        confidence = cls.parse_confidence(text)

        return Sourcing(
            score=score,
            reasoning=field_value(text=text, label="Final Explanation") or "",
            confidence=confidence,
        )

    @staticmethod
    def numeric_rating(score: Sourcing) -> int:
        """Convert a score to a numeric rating for aggregation.

        Args:
            score: The score to convert.

        Returns:
            A numeric rating (0-10) for the score.
        """
        return list(SourcingEnum).index(score.score)
