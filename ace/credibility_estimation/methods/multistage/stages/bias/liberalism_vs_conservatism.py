from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, auto

from ace.credibility_estimation.agent import Agent
from ace.credibility_estimation.logging import AgentLogger
from ace.credibility_estimation.methods.multistage.confidence import FIVE_POINT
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


class LiberalismVsConservatismEnum(StrEnum):
    STRONG_PROGRESSIVE_LIBERALISM = auto()
    PROGRESSIVE_LIBERALISM = auto()
    MODERATE_PROGRESSIVE_LIBERALISM = auto()
    MILD_PROGRESSIVE_LIBERALISM = auto()
    BALANCED = auto()
    MILD_TRADITIONAL_CONSERVATISM = auto()
    MODERATE_TRADITIONAL_CONSERVATISM = auto()
    TRADITIONAL_CONSERVATISM = auto()
    STRONG_TRADITIONAL_CONSERVATISM = auto()


def map_liberalism_vs_conservatism_score_to_enum(
    score: float,
) -> LiberalismVsConservatismEnum:
    """Map a numeric score to the corresponding LiberalismVsConservatismEnum value.

    Args:
        score: A numeric score between -4 and 4.

    Returns:
        The corresponding LiberalismVsConservatismEnum value.
    """
    if score == -4:
        return LiberalismVsConservatismEnum.STRONG_PROGRESSIVE_LIBERALISM
    elif score == -3:
        return LiberalismVsConservatismEnum.PROGRESSIVE_LIBERALISM
    elif score == -2:
        return LiberalismVsConservatismEnum.MODERATE_PROGRESSIVE_LIBERALISM
    elif score == -1:
        return LiberalismVsConservatismEnum.MILD_PROGRESSIVE_LIBERALISM
    elif score == 0:
        return LiberalismVsConservatismEnum.BALANCED
    elif score == 1:
        return LiberalismVsConservatismEnum.MILD_TRADITIONAL_CONSERVATISM
    elif score == 2:
        return LiberalismVsConservatismEnum.MODERATE_TRADITIONAL_CONSERVATISM
    elif score == 3:
        return LiberalismVsConservatismEnum.TRADITIONAL_CONSERVATISM
    elif score == 4:
        return LiberalismVsConservatismEnum.STRONG_TRADITIONAL_CONSERVATISM
    else:
        raise ValueError("Score must be an integer between -4 and 4.")


def map_liberalism_vs_conservatism_enum_to_score(
    score: LiberalismVsConservatismEnum,
) -> float:
    """Map a LiberalismVsConservatismEnum value to the signed MBFC bias scale.

    Args:
        score: The enum value to map.

    Returns:
        A numeric score between -10 (progressive) and 10 (traditional conservative).
    """
    if score == LiberalismVsConservatismEnum.STRONG_PROGRESSIVE_LIBERALISM:
        return -10.0
    elif score == LiberalismVsConservatismEnum.PROGRESSIVE_LIBERALISM:
        return -7.5
    elif score == LiberalismVsConservatismEnum.MODERATE_PROGRESSIVE_LIBERALISM:
        return -5.0
    elif score == LiberalismVsConservatismEnum.MILD_PROGRESSIVE_LIBERALISM:
        return -2.5
    elif score == LiberalismVsConservatismEnum.BALANCED:
        return 0.0
    elif score == LiberalismVsConservatismEnum.MILD_TRADITIONAL_CONSERVATISM:
        return 2.5
    elif score == LiberalismVsConservatismEnum.MODERATE_TRADITIONAL_CONSERVATISM:
        return 5.0
    elif score == LiberalismVsConservatismEnum.TRADITIONAL_CONSERVATISM:
        return 7.5
    elif score == LiberalismVsConservatismEnum.STRONG_TRADITIONAL_CONSERVATISM:
        return 10.0
    else:
        raise ValueError("Score must be a LiberalismVsConservatismEnum member.")


@dataclass(frozen=True)
class LiberalismVsConservatism(Score):
    score: LiberalismVsConservatismEnum


class LiberalismVsConservatismStage(BaseStage):
    name = "liberalism_vs_conservatism_stage"
    CONFIDENCE_SCALE = FIVE_POINT

    MAX_ITERATIONS = 10
    EXCLUDE_DOMAINS: list[str] = ["mediabiasfactcheck.com"]

    def __init__(
        self,
        provider: LLMProvider,
        logger: AgentLogger | None = None,
        max_iterations: int | None = None,
    ) -> None:
        super().__init__(provider=provider, max_iterations=max_iterations)
        self.system_prompt = self.render_system_prompt(
            "agent_liberalism_vs_conservatism_system"
        )
        self.agent = self._build_agent(logger)

    async def run(self, url: str) -> tuple[LiberalismVsConservatism, Telemetry]:
        prompt = self.prompt_loader.render(
            "agent_liberalism_vs_conservatism_user", url=url
        )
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
    def _parse(cls, final_text: str | None) -> LiberalismVsConservatism:
        text = final_text or ""

        confidence = cls.parse_confidence(text)
        if confidence.is_abstention:
            score = LiberalismVsConservatismEnum.BALANCED
            reasoning = "The agent chose to abstain from providing a rating."
            return LiberalismVsConservatism(
                score=score,
                reasoning=reasoning,
                confidence=confidence,
            )

        rating = numeric_field(text=text, label="Liberalism vs. Conservatism rating")
        if rating is None:
            raise ValueError(
                "Liberalism vs. Conservatism rating not found in the output."
            )
        rating = max(-4, min(4, rating))
        score = map_liberalism_vs_conservatism_score_to_enum(rating)

        return LiberalismVsConservatism(
            score=score,
            reasoning=field_value(text=text, label="Final Explanation") or "",
            confidence=confidence,
        )

    @staticmethod
    def numeric_rating(score: LiberalismVsConservatism) -> float:
        """Convert a score to a numeric rating for aggregation.

        Args:
            score: The score to convert.

        Returns:
            A numeric rating on the signed MBFC bias scale (-10 to 10).
        """
        return map_liberalism_vs_conservatism_enum_to_score(score.score)
