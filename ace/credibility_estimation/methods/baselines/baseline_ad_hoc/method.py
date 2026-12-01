from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from ace.credibility_estimation.logging import AgentLogger
from ace.credibility_estimation.methods.base import (
    BaseBiasMethod,
    BaseFactualityMethod,
)
from ace.credibility_estimation.methods.baselines.direct_rating import (
    BIAS,
    FACTUALITY,
    Axis,
    DirectRating,
    DirectRatingStage,
)
from ace.credibility_estimation.methods.models import (
    BiasRating,
    DimensionRating,
    FactualityRating,
)
from ace.credibility_estimation.providers.base import LLMProvider
from ace.credibility_estimation.telemetry import Telemetry
from ace.credibility_estimation.tools.url_fetch import UrlFetchTool
from ace.env import REPO_ROOT
from ace.socials.parser import normalize_url
from ace.socials.platforms import platform_for_domain
from ace.socials.url import parse_url

UNKNOWN = "unknown"
MBFC_SOURCES_CSV = REPO_ROOT / "data" / "mbfc_sources.csv"

logger = logging.getLogger(__name__)
SCRAPE_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class SourceMetadata:
    name: str
    country: str


class SourceMetadataLookup:
    def __init__(self, path: Path = MBFC_SOURCES_CSV) -> None:
        """Index the list by registered domain.

        Args:
            path: CSV with ``source_url``, ``source_name``, ``domain`` and
                ``country`` per MBFC source, in MBFC id order. Without it every
                source's name and country are unknown.
        """
        self.by_domain: dict[str, list[dict[str, str]]] = {}
        if not Path(path).is_file():
            logger.warning(
                "no source list at %s, rating with name and country unknown", path
            )
            return
        with Path(path).open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["domain"]:
                    self.by_domain.setdefault(row["domain"].lower(), []).append(row)

    def lookup(self, url: str) -> SourceMetadata:
        """The name and country of the MBFC source *url* belongs to.

        Among the sources on *url*'s registered domain, one whose
        ``source_url`` is *url* wins; several sources and none of them exact
        leave the source unknown rather than guessed. A social platform's
        domain is no source identity and matches nothing.

        Args:
            url: The source URL as given to the method.

        Returns:
            The metadata, with :data:`UNKNOWN` for whatever is not on record.
        """
        sources = self._domain_sources(url=url)
        exact = [source for source in sources if source["source_url"] == url]
        candidates = exact or (sources if len(sources) == 1 else [])
        if not candidates:
            return SourceMetadata(name=UNKNOWN, country=UNKNOWN)
        source = candidates[0]
        return SourceMetadata(
            name=source["source_name"] or UNKNOWN,
            country=source["country"] or UNKNOWN,
        )

    def _domain_sources(self, url: str) -> list[dict[str, str]]:
        parsed = parse_url(url)
        domain = parsed.registered_domain.lower() if parsed else ""
        if not domain or platform_for_domain(domain):
            return []
        return self.by_domain.get(domain, [])


class AdHocBaseline[R: DimensionRating]:
    """Rates a source on :attr:`AXIS` from its scraped homepage, without tools.

    The one rating, confidence and explanation answer every dimension of the
    axis' rating and are its score.
    """

    AXIS: ClassVar[Axis]

    def __init__(
        self,
        provider: LLMProvider,
        logger: AgentLogger | None = None,
        max_iterations: int | None = None,
    ) -> None:
        self.provider = provider
        self.logger = logger
        self.max_iterations = max_iterations
        self.fetch_tool = UrlFetchTool(timeout=SCRAPE_TIMEOUT_SECONDS)
        self.metadata_lookup = SourceMetadataLookup()

    async def run(self, url: str) -> tuple[R, Telemetry]:
        """Scrape and rate one source URL.

        Args:
            url: The source URL to evaluate; a bare domain is fetched over https.

        Returns:
            The rating and the agent's telemetry.
        """
        homepage = normalize_url(url.strip().lstrip("."))
        metadata = self.metadata_lookup.lookup(url=url)
        stage = self._stage()
        rating, telemetry = await stage.run(
            url=homepage,
            name=metadata.name,
            country=metadata.country,
            content=await self._scrape(homepage=homepage),
        )
        return stage.to_rating(rating=rating), telemetry

    async def _scrape(self, homepage: str) -> str:
        result = await self.fetch_tool.execute({"url": homepage})
        if result.is_error or not isinstance(result.content, dict):
            logger.warning(
                "could not scrape %s, rating without it: %s", homepage, result.content
            )
            return ""
        return str(result.content.get("content") or "")

    def _stage(self) -> DirectRatingStage:
        return DirectRatingStage(
            provider=self.provider,
            axis=self.AXIS,
            prompt_prefix=f"agent_ad_hoc_{self.AXIS.name}",
            max_iterations=self.max_iterations,
            logger=self.logger,
        )


class AdHocFactualityBaseline(AdHocBaseline[FactualityRating], BaseFactualityMethod):
    NAME = "ad_hoc_factuality"
    DESCRIPTION = (
        "Ad-hoc baseline: one tool-less agent rates factuality from the "
        "source's scraped homepage."
    )
    AXIS = FACTUALITY


class AdHocBiasBaseline(AdHocBaseline[BiasRating], BaseBiasMethod):
    NAME = "ad_hoc_bias"
    DESCRIPTION = (
        "Ad-hoc baseline: one tool-less agent rates bias from the source's "
        "scraped homepage."
    )
    AXIS = BIAS


class PromptOnlyRatingStage(DirectRatingStage):
    def parse(self, final_text: str | None) -> DirectRating:
        try:
            answer = json.loads(final_text or "")
        except ValueError:
            answer = None
        if isinstance(answer, dict) and self.axis.label in answer:
            final_text = f"**{self.axis.label}:** {answer[self.axis.label]}"
        return super().parse(final_text)


class AdHocPromptOnlyBaseline[R: DimensionRating]:
    """Rates a source on :attr:`AXIS` from its URL alone, without page, tools or confidence."""

    AXIS: ClassVar[Axis]

    def __init__(
        self,
        provider: LLMProvider,
        logger: AgentLogger | None = None,
        max_iterations: int | None = None,
    ) -> None:
        self.provider = provider
        self.logger = logger
        self.max_iterations = max_iterations

    async def run(self, url: str) -> tuple[R, Telemetry]:
        stage = PromptOnlyRatingStage(
            provider=self.provider,
            axis=self.AXIS,
            prompt_prefix=f"agent_ad_hoc_prompt_only_{self.AXIS.name}",
            max_iterations=self.max_iterations,
            logger=self.logger,
            asks_confidence=False,
            date_note=False,
        )
        rating, telemetry = await stage.run(url=url)
        return stage.to_rating(rating=rating), telemetry


class AdHocPromptOnlyFactualityBaseline(
    AdHocPromptOnlyBaseline[FactualityRating], BaseFactualityMethod
):
    NAME = "ad_hoc_prompt_only_factuality"
    DESCRIPTION = (
        "Prompt-only ad-hoc baseline: one tool-less agent rates factuality from "
        "the source URL alone."
    )
    AXIS = FACTUALITY


class AdHocPromptOnlyBiasBaseline(AdHocPromptOnlyBaseline[BiasRating], BaseBiasMethod):
    NAME = "ad_hoc_prompt_only_bias"
    DESCRIPTION = (
        "Prompt-only ad-hoc baseline: one tool-less agent rates bias from the "
        "source URL alone."
    )
    AXIS = BIAS
