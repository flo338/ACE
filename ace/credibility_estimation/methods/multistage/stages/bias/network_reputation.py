from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, auto

from ace.credibility_estimation.agent import Agent
from ace.credibility_estimation.logging import AgentLogger
from ace.credibility_estimation.methods.models import Score
from ace.credibility_estimation.methods.multistage.confidence import FIVE_POINT
from ace.credibility_estimation.methods.multistage.parsing import (
    field_value,
    numeric_field,
)
from ace.credibility_estimation.methods.multistage.stages.base_stage import BaseStage
from ace.credibility_estimation.pricing import pricing_for
from ace.credibility_estimation.providers.base import LLMProvider
from ace.credibility_estimation.telemetry import Telemetry
from ace.credibility_estimation.tools.url_fetch import UrlFetchTool
from ace.credibility_estimation.tools.web_search import WebSearchTool


class NetworkReputationEnum(StrEnum):
    EXTREME_LEFT_REPUTATION = auto()
    STRONG_LEFT_REPUTATION = auto()
    LEFT_REPUTATION = auto()
    LEFT_CENTER_REPUTATION = auto()
    CENTERED_REPUTATION = auto()
    RIGHT_CENTER_REPUTATION = auto()
    RIGHT_REPUTATION = auto()
    STRONG_RIGHT_REPUTATION = auto()
    EXTREME_RIGHT_REPUTATION = auto()


def map_network_reputation_score_to_enum(
    score: float,
) -> NetworkReputationEnum:
    """Map a numeric score to the corresponding NetworkReputationEnum value.

    Args:
        score: A numeric score between -4 and 4.

    Returns:
        The corresponding NetworkReputationEnum value.
    """
    if score == -4:
        return NetworkReputationEnum.EXTREME_LEFT_REPUTATION
    elif score == -3:
        return NetworkReputationEnum.STRONG_LEFT_REPUTATION
    elif score == -2:
        return NetworkReputationEnum.LEFT_REPUTATION
    elif score == -1:
        return NetworkReputationEnum.LEFT_CENTER_REPUTATION
    elif score == 0:
        return NetworkReputationEnum.CENTERED_REPUTATION
    elif score == 1:
        return NetworkReputationEnum.RIGHT_CENTER_REPUTATION
    elif score == 2:
        return NetworkReputationEnum.RIGHT_REPUTATION
    elif score == 3:
        return NetworkReputationEnum.STRONG_RIGHT_REPUTATION
    elif score == 4:
        return NetworkReputationEnum.EXTREME_RIGHT_REPUTATION
    else:
        raise ValueError("Score must be an integer between -4 and 4.")


def map_network_reputation_enum_to_score(
    score: NetworkReputationEnum,
) -> float:
    if score == NetworkReputationEnum.EXTREME_LEFT_REPUTATION:
        return -10.0
    elif score == NetworkReputationEnum.STRONG_LEFT_REPUTATION:
        return -7.5
    elif score == NetworkReputationEnum.LEFT_REPUTATION:
        return -5.0
    elif score == NetworkReputationEnum.LEFT_CENTER_REPUTATION:
        return -2.5
    elif score == NetworkReputationEnum.CENTERED_REPUTATION:
        return 0.0
    elif score == NetworkReputationEnum.RIGHT_CENTER_REPUTATION:
        return 2.5
    elif score == NetworkReputationEnum.RIGHT_REPUTATION:
        return 5.0
    elif score == NetworkReputationEnum.STRONG_RIGHT_REPUTATION:
        return 7.5
    elif score == NetworkReputationEnum.EXTREME_RIGHT_REPUTATION:
        return 10.0
    else:
        raise ValueError("Score must be a NetworkReputationEnum member.")


@dataclass(frozen=True)
class NetworkReputation(Score):
    score: NetworkReputationEnum


class BiasReputationWebStage(BaseStage):
    name = "bias_reputation_web_stage"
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
            "agent_bias_reputation_web_system"
        )
        self.agent = self._build_agent(logger)

    async def run(self, url: str) -> tuple[NetworkReputation, Telemetry]:
        prompt = self.prompt_loader.render("agent_bias_reputation_user", url=url)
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
    def _parse(cls, final_text: str | None) -> NetworkReputation:
        text = final_text or ""

        confidence = cls.parse_confidence(text)
        if confidence.is_abstention:
            return NetworkReputation(
                score=NetworkReputationEnum.CENTERED_REPUTATION,
                reasoning="The agent chose to abstain from providing a rating.",
                confidence=confidence,
            )

        rating = numeric_field(text=text, label="Political reputation rating")
        if rating is None:
            raise ValueError("Network reputation rating not found in the output.")
        rating = max(-4, min(4, rating))
        score = map_network_reputation_score_to_enum(rating)

        return NetworkReputation(
            score=score,
            reasoning=field_value(text=text, label="Final Explanation") or "",
            confidence=confidence,
        )

    @staticmethod
    def numeric_rating(score: NetworkReputation) -> float:
        """Convert a score to a numeric rating.

        Args:
            score: The score to convert.

        Returns:
            A numeric rating on the signed MBFC bias scale, from -10 (the source
            is cited approvingly by the left) to 10 (by the right).
        """
        return map_network_reputation_enum_to_score(score.score)
