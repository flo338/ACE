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


class EconomicSystemEnum(StrEnum):
    COMMUNISM = auto()
    SOCIALISM = auto()
    DEMOCRATIC_SOCIALISM = auto()
    REGULATED_MARKET_ECONOMY = auto()
    CENTRISM = auto()
    MODERATELY_REGULATED_CAPITALISM = auto()
    CLASSICAL_LIBERALISM = auto()
    LIBERTARIANISM = auto()
    RADICAL_LAISSEZ_FAIRE_CAPITALISM = auto()


def map_economic_system_score_to_enum(score: float) -> EconomicSystemEnum:
    """Map a numeric score to the corresponding EconomicSystemEnum value.

    Args:
        score: A numeric score between -4 and 4.

    Returns:
        The corresponding EconomicSystemEnum value.
    """
    if score == -4:
        return EconomicSystemEnum.COMMUNISM
    elif score == -3:
        return EconomicSystemEnum.SOCIALISM
    elif score == -2:
        return EconomicSystemEnum.DEMOCRATIC_SOCIALISM
    elif score == -1:
        return EconomicSystemEnum.REGULATED_MARKET_ECONOMY
    elif score == 0:
        return EconomicSystemEnum.CENTRISM
    elif score == 1:
        return EconomicSystemEnum.MODERATELY_REGULATED_CAPITALISM
    elif score == 2:
        return EconomicSystemEnum.CLASSICAL_LIBERALISM
    elif score == 3:
        return EconomicSystemEnum.LIBERTARIANISM
    elif score == 4:
        return EconomicSystemEnum.RADICAL_LAISSEZ_FAIRE_CAPITALISM
    else:
        raise ValueError("Score must be an integer between -4 and 4.")


def map_economic_system_enum_to_score(score: EconomicSystemEnum) -> float:
    """Map an EconomicSystemEnum value to the signed MBFC bias scale.

    Args:
        score: The enum value to map.

    Returns:
        A numeric score between -10 (communism) and 10 (laissez-faire capitalism).
    """
    if score == EconomicSystemEnum.COMMUNISM:
        return -10.0
    elif score == EconomicSystemEnum.SOCIALISM:
        return -7.5
    elif score == EconomicSystemEnum.DEMOCRATIC_SOCIALISM:
        return -5.0
    elif score == EconomicSystemEnum.REGULATED_MARKET_ECONOMY:
        return -2.5
    elif score == EconomicSystemEnum.CENTRISM:
        return 0.0
    elif score == EconomicSystemEnum.MODERATELY_REGULATED_CAPITALISM:
        return 2.5
    elif score == EconomicSystemEnum.CLASSICAL_LIBERALISM:
        return 5.0
    elif score == EconomicSystemEnum.LIBERTARIANISM:
        return 7.5
    elif score == EconomicSystemEnum.RADICAL_LAISSEZ_FAIRE_CAPITALISM:
        return 10.0
    else:
        raise ValueError("Score must be an EconomicSystemEnum member.")


@dataclass(frozen=True)
class EconomicSystem(Score):
    score: EconomicSystemEnum


class EconomicSystemStage(BaseStage):
    name = "economic_system_stage"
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
        self.system_prompt = self.render_system_prompt("agent_economy_system")
        self.agent = self._build_agent(logger)

    async def run(self, url: str) -> tuple[EconomicSystem, Telemetry]:
        prompt = self.prompt_loader.render("agent_economy_user", url=url)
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
    def _parse(cls, final_text: str | None) -> EconomicSystem:
        text = final_text or ""

        confidence = cls.parse_confidence(text)
        if confidence.is_abstention:
            score = EconomicSystemEnum.CENTRISM
            reasoning = "The agent chose to abstain from providing a rating."
            return EconomicSystem(
                score=score,
                reasoning=reasoning,
                confidence=confidence,
            )

        rating = numeric_field(text=text, label="Economic System Rating")
        if rating is None:
            raise ValueError("Economic System Rating not found in the output.")
        rating = max(-4, min(4, rating))
        score = map_economic_system_score_to_enum(rating)

        return EconomicSystem(
            score=score,
            reasoning=field_value(text=text, label="Final Explanation") or "",
            confidence=confidence,
        )

    @staticmethod
    def numeric_rating(score: EconomicSystem) -> float:
        """Convert a score to a numeric rating for aggregation.

        Args:
            score: The score to convert.

        Returns:
            A numeric rating on the signed MBFC bias scale (-10 to 10).
        """
        return map_economic_system_enum_to_score(score.score)
