from __future__ import annotations

from typing import ClassVar

from ace.credibility_estimation.methods.models import Bias
from ace.credibility_estimation.methods.multistage.stages.base_stage import BaseStage
from ace.credibility_estimation.methods.multistage.stages.bias.economic_system import (
    EconomicSystemStage,
)
from ace.credibility_estimation.methods.multistage.stages.bias.editorial_bias import (
    EditorialBiasStage,
)
from ace.credibility_estimation.methods.multistage.stages.bias.liberalism_vs_conservatism import (
    LiberalismVsConservatismStage,
)
from ace.credibility_estimation.methods.multistage.stages.bias.network_reputation import (
    BiasReputationWebStage,
)
from ace.credibility_estimation.methods.multistage.stages.bias.news_reporting_balance import (
    NewsReportingBalanceStage,
)
from ace.credibility_estimation.methods.multistage.stages.full_stage import FullStage


class BiasStage(FullStage[Bias]):
    name = "bias_stage"

    STAGES: ClassVar[dict[str, type[BaseStage]]] = {
        "economic_system": EconomicSystemStage,
        "liberalism_vs_conservatism": LiberalismVsConservatismStage,
        "news_reporting_balance": NewsReportingBalanceStage,
        "editorial_bias": EditorialBiasStage,
        "network_reputation_web": BiasReputationWebStage,
    }

    LABELS: ClassVar[dict[str, str]] = {
        "economic_system": "Economic System",
        "liberalism_vs_conservatism": "Liberalism vs. Conservatism",
        "news_reporting_balance": "News Reporting Balance",
        "editorial_bias": "Editorial Bias",
        "network_reputation_web": "Reputation",
    }

    AGGREGATED_DIMENSIONS: ClassVar[tuple[str, ...]] = (
        "economic_system",
        "liberalism_vs_conservatism",
        "news_reporting_balance",
        "editorial_bias",
        "network_reputation_web",
    )
    CONFIDENCE_DIMENSION: ClassVar[str] = "network_reputation_web"
    RESULT: ClassVar[type[Bias]] = Bias
