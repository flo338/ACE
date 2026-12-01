from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Callable, ClassVar

from ace.credibility_estimation.agent import Agent
from ace.credibility_estimation.methods.models import Confidence, Score
from ace.credibility_estimation.methods.multistage.confidence import (
    FIVE_POINT,
    ConfidenceScale,
    active,
)
from ace.credibility_estimation.prompts import PromptLoader
from ace.credibility_estimation.providers.base import LLMProvider
from ace.credibility_estimation.telemetry import Telemetry

logger = logging.getLogger(__name__)


class UnparsedAnswer(ValueError):
    """An answer unparseable even after the schema follow-up, with both turns' telemetry."""

    def __init__(self, message: str, telemetry: Telemetry) -> None:
        super().__init__(message)
        self.telemetry = telemetry


class BaseStage[S: Score](ABC):
    name: ClassVar[str]
    CONFIDENCE_SCALE: ClassVar[ConfidenceScale] = FIVE_POINT
    SCHEMA_PROMPT: ClassVar[str] = "Bring your answer into the correct response schema."
    MAX_ITERATIONS: ClassVar[int] = 10

    def __init__(
        self, provider: LLMProvider, max_iterations: int | None = None
    ) -> None:
        """Store the runtime for the concrete stage to build its agent.

        Args:
            provider: The LLM provider the stage's agents run on.
            max_iterations: The agent's tool-call budget; ``None`` keeps
                :attr:`MAX_ITERATIONS`.
        """
        self.provider = provider
        self.max_iterations = (
            self.MAX_ITERATIONS if max_iterations is None else max_iterations
        )
        self.prompt_loader = PromptLoader()

    @classmethod
    def confidence_scale(cls) -> ConfidenceScale:
        """The scale in force: the run-wide override, else this stage's own."""
        return active(cls.CONFIDENCE_SCALE)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "confidence_scale":
            raise AttributeError(
                "a stage's confidence scale is fixed when it is built, because "
                "its prompt asks for that scale. Select it *before* "
                f"constructing: `confidence.use({value.name!r})` for the whole "
                f"run, or `{type(self).__name__}.CONFIDENCE_SCALE = <scale>` "
                "for this stage alone."
                if isinstance(value, ConfidenceScale)
                else "confidence_scale is not assignable on a stage instance"
            )
        super().__setattr__(name, value)

    @classmethod
    def parse_confidence(cls, text: str) -> Confidence:
        """Read the agent's confidence field on whichever scale is in force.

        Args:
            text: The sub-agent's final answer.

        Returns:
            The confidence, whose score is ``None`` when the agent named none.
        """
        return Confidence(score=cls.confidence_scale().parse(text), reasoning="N/A")

    def render_system_prompt(self, name: str, **variables: Any) -> str:
        """Render a system prompt, supplying the confidence scale it asks for.

        Args:
            name: The template's name.
            **variables: The template's own render variables.

        Returns:
            The rendered prompt.
        """
        return self.prompt_loader.render(
            name, confidence=self.confidence_scale(), **variables
        )

    async def run_parsed[T](
        self, agent: Agent, prompt: str, parse: Callable[[str | None], T]
    ) -> tuple[T, Telemetry]:
        """Run *agent* on *prompt* and parse its answer, asking once for the schema on a miss.

        A miss is an empty answer or a ``ValueError`` from *parse*. The agent is
        then sent :attr:`SCHEMA_PROMPT` in the same conversation and that answer
        is parsed as-is, so a stage that reads an empty answer as an abstention
        still does so.

        Args:
            agent: The sub-agent to run.
            prompt: The user prompt to run it on.
            parse: Reads the agent's final answer; raises ``ValueError`` when
                the answer lacks what it needs.

        Returns:
            The parsed answer and the merged telemetry of both turns, so the
            follow-up counts toward tokens and cost.

        Raises:
            UnparsedAnswer: If the follow-up's answer cannot be parsed either.
        """
        result = await agent.run(prompt)
        if (result.final_text or "").strip():
            try:
                return parse(result.final_text), Telemetry.merge(
                    records=[result.telemetry]
                )
            except ValueError as exc:
                miss = str(exc)
        else:
            miss = "empty answer"
        logger.warning("%s: %s; asking for the response schema", self.name, miss)
        follow_up = await agent.run(self.SCHEMA_PROMPT, extra_messages=result.messages)
        telemetry = Telemetry.merge(records=[result.telemetry, follow_up.telemetry])
        try:
            return parse(follow_up.final_text), telemetry
        except ValueError as exc:
            raise UnparsedAnswer(str(exc), telemetry=telemetry) from exc

    @abstractmethod
    async def run(self, url: str) -> tuple[S, Telemetry]:
        ...

    @staticmethod
    @abstractmethod
    def numeric_rating(score: Any) -> float:
        ...
