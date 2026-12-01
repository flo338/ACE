from __future__ import annotations

from typing import ClassVar

from ace.credibility_estimation.methods.base import BaseFactualityMethod
from ace.credibility_estimation.methods.models import Factuality, FactualityRating
from ace.credibility_estimation.methods.multistage.method import MultistageMethod
from ace.credibility_estimation.methods.multistage.stages.factuality.full_stage import (
    FactualityStage,
)


class FactualityMethod(
    MultistageMethod[Factuality, FactualityRating], BaseFactualityMethod
):
    NAME = "multistage_factuality"
    DESCRIPTION = (
        "Multistage factuality: transparency, failed fact-checks, reputation, "
        "sourcing and headlines sub-agents with web search."
    )
    STAGE: ClassVar[type[FactualityStage]] = FactualityStage
    RATING: ClassVar[type[FactualityRating]] = FactualityRating

    DIMENSIONS: ClassVar[dict[str, str]] = {
        "transparency": "transparency",
        "failed_fact_checks_web": "failed_fact_checks",
        "network_reputation_web": "reputation",
        "sourcing": "sourcing_quality",
        "headlines": "headlines_quality",
    }
    FEATURES: ClassVar[dict[str, str]] = {
        "transparency": "pred_transparency",
        "failed_fact_checks": "pred_failed_fact_checks_web",
        "reputation": "pred_network_reputation_web",
        "sourcing_quality": "pred_sourcing",
        "headlines_quality": "pred_headlines",
    }
    AGGREGATED: ClassVar[tuple[str, ...]] = (
        "transparency",
        "failed_fact_checks",
        "reputation",
        "sourcing_quality",
    )
    FEATURE_PREFIX: ClassVar[str] = "pred_"

    @classmethod
    def _flatten(cls, result: Factuality) -> FactualityRating:
        dimensions = cls._dimension_fields(result=result)
        if (transparency := result.dimension_scores.get("transparency")) is None:
            return FactualityRating(**dimensions)
        return FactualityRating(
            name=transparency.source_name,
            ownership=transparency.ownership,
            funding=transparency.funding,
            authors=transparency.authors,
            mission=transparency.mission,
            media_type=transparency.media_type,
            country=transparency.country,
            **{
                f"{profile.platform}_handle": profile.account_key
                for profile in transparency.social_profiles
            },
            **dimensions,
        )
