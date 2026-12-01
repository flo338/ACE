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


class EditorialBiasEnum(StrEnum):
    EXTREME_LEFT = auto()
    STRONG_LEFT = auto()
    MODERATE_LEFT = auto()
    MILD_LEFT = auto()
    BALANCED = auto()
    MILD_RIGHT = auto()
    MODERATE_RIGHT = auto()
    STRONG_RIGHT = auto()
    EXTREME_RIGHT = auto()


def map_editorial_bias_score_to_enum(score: float) -> EditorialBiasEnum:
    """Map a numeric score to the corresponding EditorialBiasEnum value.

    Args:
        score: A numeric score between -4 and 4.

    Returns:
        The corresponding EditorialBiasEnum value.
    """
    if score == -4:
        return EditorialBiasEnum.EXTREME_LEFT
    elif score == -3:
        return EditorialBiasEnum.STRONG_LEFT
    elif score == -2:
        return EditorialBiasEnum.MODERATE_LEFT
    elif score == -1:
        return EditorialBiasEnum.MILD_LEFT
    elif score == 0:
        return EditorialBiasEnum.BALANCED
    elif score == 1:
        return EditorialBiasEnum.MILD_RIGHT
    elif score == 2:
        return EditorialBiasEnum.MODERATE_RIGHT
    elif score == 3:
        return EditorialBiasEnum.STRONG_RIGHT
    elif score == 4:
        return EditorialBiasEnum.EXTREME_RIGHT
    else:
        raise ValueError("Score must be an integer between -4 and 4.")


def map_editorial_bias_enum_to_score(score: EditorialBiasEnum) -> float:
    """Map an EditorialBiasEnum value to the signed MBFC bias scale.

    Args:
        score: The enum value to map.

    Returns:
        A numeric score between -10 (extreme left) and 10 (extreme right).
    """
    if score == EditorialBiasEnum.EXTREME_LEFT:
        return -10.0
    elif score == EditorialBiasEnum.STRONG_LEFT:
        return -7.5
    elif score == EditorialBiasEnum.MODERATE_LEFT:
        return -5.0
    elif score == EditorialBiasEnum.MILD_LEFT:
        return -2.5
    elif score == EditorialBiasEnum.BALANCED:
        return 0.0
    elif score == EditorialBiasEnum.MILD_RIGHT:
        return 2.5
    elif score == EditorialBiasEnum.MODERATE_RIGHT:
        return 5.0
    elif score == EditorialBiasEnum.STRONG_RIGHT:
        return 7.5
    elif score == EditorialBiasEnum.EXTREME_RIGHT:
        return 10.0
    else:
        raise ValueError("Score must be an EditorialBiasEnum member.")


@dataclass(frozen=True)
class EditorialBias(Score):
    score: EditorialBiasEnum


class EditorialBiasStage(BaseStage):
    name = "editorial_bias_stage"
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
        self.system_prompt = self.render_system_prompt("agent_editorial_bias_system")
        self.agent = self._build_agent(logger)

    async def run(self, url: str) -> tuple[EditorialBias, Telemetry]:
        prompt = self.prompt_loader.render("agent_editorial_bias_user", url=url)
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
    def _parse(cls, final_text: str | None) -> EditorialBias:
        text = final_text or ""

        confidence = cls.parse_confidence(text)
        if confidence.is_abstention:
            return EditorialBias(
                score=EditorialBiasEnum.BALANCED,
                reasoning="The agent chose to abstain from providing a rating.",
                confidence=confidence,
            )

        rating = numeric_field(text=text, label="Editorial Bias Rating")
        if rating is None:
            raise ValueError("Editorial bias rating not found in the output.")
        rating = max(-4, min(4, rating))
        score = map_editorial_bias_score_to_enum(rating)

        return EditorialBias(
            score=score,
            reasoning=field_value(text=text, label="Final Explanation") or "",
            confidence=confidence,
        )

    @staticmethod
    def numeric_rating(score: EditorialBias) -> float:
        """Convert a score to a numeric rating for aggregation.

        Args:
            score: The score to convert.

        Returns:
            A numeric rating on the signed MBFC bias scale (-10 to 10).
        """
        return map_editorial_bias_enum_to_score(score.score)
