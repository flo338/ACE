from __future__ import annotations

from typing import ClassVar

from ace.credibility_estimation.methods.models import Factuality
from ace.credibility_estimation.methods.multistage.stages.base_stage import BaseStage
from ace.credibility_estimation.methods.multistage.stages.factuality.failed_fact_checks import (
    FailedFactChecksWebStage,
)
from ace.credibility_estimation.methods.multistage.stages.factuality.headlines import (
    HeadlinesStage,
)
from ace.credibility_estimation.methods.multistage.stages.factuality.network_reputation import (
    NetworkReputationWebStage,
)
from ace.credibility_estimation.methods.multistage.stages.factuality.sourcing import (
    SourcingStage,
)
from ace.credibility_estimation.methods.multistage.stages.factuality.transparency import (
    TransparencyStage,
)
from ace.credibility_estimation.methods.multistage.stages.full_stage import FullStage


class FactualityStage(FullStage[Factuality]):
    name = "factuality_stage"

    STAGES: ClassVar[dict[str, type[BaseStage]]] = {
        "transparency": TransparencyStage,
        "failed_fact_checks_web": FailedFactChecksWebStage,
        "network_reputation_web": NetworkReputationWebStage,
        "sourcing": SourcingStage,
        "headlines": HeadlinesStage,
    }

    LABELS: ClassVar[dict[str, str]] = {
        "transparency": "Transparency",
        "failed_fact_checks_web": "Failed Fact Checks",
        "network_reputation_web": "Reputation",
        "sourcing": "Sourcing",
        "headlines": "Headlines",
    }

    AGGREGATED_DIMENSIONS: ClassVar[tuple[str, ...]] = (
        "transparency",
        "failed_fact_checks_web",
        "network_reputation_web",
        "sourcing",
    )
    CONFIDENCE_DIMENSION: ClassVar[str] = "network_reputation_web"
    RESULT: ClassVar[type[Factuality]] = Factuality
