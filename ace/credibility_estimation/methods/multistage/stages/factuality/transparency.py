from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum, auto
from typing import ClassVar

from ace.credibility_estimation.agent import Agent
from ace.credibility_estimation.logging import AgentLogger
from ace.credibility_estimation.methods.multistage.stages.base_stage import BaseStage
from ace.credibility_estimation.methods.models import (
    CONFIDENCE_SCORES,
    Confidence,
    ConfidenceLevel,
    Score,
)
from ace.credibility_estimation.methods.multistage.parsing import (
    field_value,
    numeric_field,
)
from ace.credibility_estimation.pricing import pricing_for
from ace.credibility_estimation.providers.base import LLMProvider
from ace.credibility_estimation.telemetry import Telemetry
from ace.credibility_estimation.tools.url_fetch import UrlFetchTool
from ace.credibility_estimation.tools.web_search import WebSearchTool
from ace.socials import SocialProfile, fathom, profile_url

_PROFILE_URL = re.compile(
    r"(?:https?://)?(?:[\w-]+\.)+[a-z]{2,}/[^\s)\]>]*", re.IGNORECASE
)
_HANDLE = re.compile(r"(?<![\w/])@([\w.-]*\w)")


class TransparencyEnum(StrEnum):
    FULLY = auto()
    NEAR_FULLY = auto()
    MOSTLY = auto()
    NEAR_MOSTLY = auto()
    NOTICEABLE_GAPS = auto()
    PARTIALLY = auto()
    LIMITED = auto()
    MINIMAL = auto()
    VERY_LIMITED = auto()
    ALMOST_NONE = auto()
    NONE = auto()


@dataclass(frozen=True)
class Transparency(Score):
    score: TransparencyEnum
    source_name: str | None = None
    ownership: str | None = None
    funding: str | None = None
    authors: str | None = None
    mission: str | None = None
    country: str | None = None
    media_type: str | None = None
    social_profiles: list[SocialProfile] = field(default_factory=list)

    @property
    def numeric_score(self) -> float:
        match self.score:
            case TransparencyEnum.FULLY:
                return 0
            case TransparencyEnum.NEAR_FULLY:
                return 1
            case TransparencyEnum.MOSTLY:
                return 2
            case TransparencyEnum.NEAR_MOSTLY:
                return 3
            case TransparencyEnum.NOTICEABLE_GAPS:
                return 4
            case TransparencyEnum.PARTIALLY:
                return 5
            case TransparencyEnum.LIMITED:
                return 6
            case TransparencyEnum.MINIMAL:
                return 7
            case TransparencyEnum.VERY_LIMITED:
                return 8
            case TransparencyEnum.ALMOST_NONE:
                return 9
            case TransparencyEnum.NONE:
                return 10


class TransparencyStage(BaseStage):
    name = "transparency_stage"

    MAX_ITERATIONS = 10
    EXCLUDE_DOMAINS: list[str] = ["mediabiasfactcheck.com"]
    SOCIAL_HANDLE_FIELDS: ClassVar[dict[str, str]] = {
        "facebook": "Facebook handle",
        "instagram": "Instagram handle",
        "twitter": "Twitter/X handle",
        "tiktok": "TikTok handle",
    }

    def __init__(
        self,
        provider: LLMProvider,
        logger: AgentLogger | None = None,
        max_iterations: int | None = None,
    ) -> None:
        super().__init__(provider=provider, max_iterations=max_iterations)
        self.system_prompt = self.render_system_prompt("agent_transparency_system")
        self.agent = self._build_agent(logger=logger)

    async def run(self, url: str) -> tuple[Transparency, Telemetry]:
        prompt = self.prompt_loader.render("agent_transparency_user", url=url)
        return await self.run_parsed(agent=self.agent, prompt=prompt, parse=self._parse)

    def _build_agent(self, logger: AgentLogger | None) -> Agent:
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
    def _parse(cls, final_text: str | None) -> Transparency:
        text = final_text or ""

        rating = numeric_field(text=text, label="Transparency rating")
        if rating is None:
            raise ValueError("Transparency rating not found in the output.")
        rating = max(0, min(10, rating))
        score = list(TransparencyEnum)[rating]

        return Transparency(
            score=score,
            source_name=field_value(text=text, label="Name of the source"),
            ownership=field_value(text=text, label="Ownership"),
            funding=field_value(text=text, label="Funding"),
            authors=field_value(text=text, label="Authors"),
            mission=field_value(text=text, label="Mission"),
            country=field_value(text=text, label="Country"),
            media_type=field_value(text=text, label="Media Type"),
            social_profiles=[
                profile
                for platform, label in cls.SOCIAL_HANDLE_FIELDS.items()
                if (
                    profile := cls._social_profile(
                        platform=platform, value=field_value(text=text, label=label)
                    )
                )
            ],
            reasoning=field_value(text=text, label="Final Explanation") or "",
            confidence=Confidence(
                score=CONFIDENCE_SCORES[ConfidenceLevel.HIGH], reasoning="N/A"
            ),
        )

    @staticmethod
    def _social_profile(platform: str, value: str | None) -> SocialProfile | None:
        if value is None:
            return None
        if url := _PROFILE_URL.search(value):
            target = url.group()
        elif handle := _HANDLE.search(value):
            target = profile_url(platform, key_field="username", handle=handle.group(1))
        else:
            return None
        fathomed = fathom(target)
        return (
            fathomed.profile
            if fathomed.platform == platform and fathomed.has_owner
            else None
        )

    @staticmethod
    def numeric_rating(score: Transparency) -> int:
        """Convert a score to a numeric rating for aggregation.

        Args:
            score: The score to convert.

        Returns:
            A numeric rating (0-10) for the score.
        """
        return list(TransparencyEnum).index(score.score)
