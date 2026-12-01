from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ace.credibility_estimation.agent import Agent
from ace.credibility_estimation.logging import AgentLogger
from ace.credibility_estimation.methods.models import (
    BiasRating,
    Confidence,
    DimensionRating,
    FactualityRating,
)
from ace.credibility_estimation.methods.multistage.parsing import (
    field_value,
    float_field,
)
from ace.credibility_estimation.methods.multistage.stages.base_stage import BaseStage
from ace.credibility_estimation.pricing import pricing_for
from ace.credibility_estimation.providers.base import LLMProvider
from ace.credibility_estimation.telemetry import Telemetry
from ace.credibility_estimation.tools.base import Tool


@dataclass(frozen=True)
class Axis:
    name: str
    label: str
    min: float
    max: float
    rating: type[DimensionRating]


FACTUALITY = Axis(
    name="factuality",
    label="Factuality Rating",
    min=0.0,
    max=10.0,
    rating=FactualityRating,
)
BIAS = Axis(name="bias", label="Bias Rating", min=-10.0, max=10.0, rating=BiasRating)


@dataclass(frozen=True)
class DirectRating:
    """The rating the agent reported, clamped to the axis' scale."""

    score: float
    reasoning: str
    confidence: Confidence | None


class DirectRatingStage(BaseStage):
    name = "direct_rating_stage"
    MAX_ITERATIONS = 1

    def __init__(
        self,
        provider: LLMProvider,
        *,
        axis: Axis,
        prompt_prefix: str,
        tools: Sequence[Tool] = (),
        max_iterations: int | None = None,
        logger: AgentLogger | None = None,
        asks_confidence: bool = True,
        date_note: bool = True,
    ) -> None:
        """Build the agent.

        Args:
            provider: The LLM provider to inject into the agent.
            axis: The axis the agent rates.
            prompt_prefix: Names the system and user prompt templates.
            tools: The agent's tools; none for a tool-less agent.
            max_iterations: The agent's tool-call budget; ``None`` keeps
                :attr:`MAX_ITERATIONS`.
            logger: Per-run agent logger, when the caller wants a run log.
            asks_confidence: Whether the prompts ask for a confidence; without
                one, no answer is read as an abstention.
            date_note: Whether the agent appends today's date to the user prompt.
        """
        super().__init__(provider=provider, max_iterations=max_iterations)
        self.axis = axis
        self.prompt_prefix = prompt_prefix
        self.asks_confidence = asks_confidence
        self.agent = Agent(
            provider=provider,
            tools=tools,
            logger=logger,
            max_iterations=self.max_iterations,
            system_prompt=self.render_system_prompt(f"{prompt_prefix}_system"),
            pricing=pricing_for(provider.config.model),
            date_note=date_note,
        )

    async def run(self, url: str, **prompt_vars: Any) -> tuple[DirectRating, Telemetry]:
        prompt = self.prompt_loader.render(
            f"{self.prompt_prefix}_user",
            url=url,
            confidence=self.confidence_scale(),
            **prompt_vars,
        )
        return await self.run_parsed(agent=self.agent, prompt=prompt, parse=self.parse)

    def parse(self, final_text: str | None) -> DirectRating:
        """Read the rating, explanation and confidence off the agent's answer.

        Raises:
            ValueError: If the answer names no rating.
        """
        text = final_text or ""
        confidence = self.parse_confidence(text) if self.asks_confidence else None
        if self.axis is BIAS and confidence is not None and confidence.is_abstention:
            return DirectRating(
                score=0.0,
                reasoning="The agent chose to abstain from providing a rating.",
                confidence=confidence,
            )

        rating = float_field(text=text, label=self.axis.label)
        if rating is None:
            raise ValueError(f"{self.axis.label} not found in the output.")
        return DirectRating(
            score=max(self.axis.min, min(self.axis.max, rating)),
            reasoning=field_value(text=text, label="Final Explanation") or "",
            confidence=confidence,
        )

    @staticmethod
    def numeric_rating(score: DirectRating) -> float:
        return score.score

    def to_rating(self, rating: DirectRating) -> DimensionRating:
        """Report *rating* as the axis' score and as every dimension's answer."""
        rated = self.axis.rating
        answer = {
            "rating": rating.score,
            "confidence": None
            if rating.confidence is None
            else rating.confidence.numeric_score,
            "explanation": rating.reasoning or None,
        }
        return rated(
            **{
                f"{dimension}_{field}": value
                for dimension in rated.DIMENSIONS
                for field, value in answer.items()
            },
            **{rated.SCORE: rating.score},
        )
