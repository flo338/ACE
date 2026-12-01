from __future__ import annotations

from typing import ClassVar

from ace.credibility_estimation.methods.base import BaseBiasMethod
from ace.credibility_estimation.methods.models import Bias, BiasRating
from ace.credibility_estimation.methods.multistage.method import MultistageMethod
from ace.credibility_estimation.methods.multistage.stages.bias.full_stage import (
    BiasStage,
)


class BiasMethod(MultistageMethod[Bias, BiasRating], BaseBiasMethod):
    NAME = "multistage_bias"
    DESCRIPTION = (
        "Multistage bias: economic system, liberalism vs. conservatism, news "
        "reporting balance, editorial bias and reputation sub-agents with web "
        "search."
    )
    STAGE: ClassVar[type[BiasStage]] = BiasStage
    RATING: ClassVar[type[BiasRating]] = BiasRating

    DIMENSIONS: ClassVar[dict[str, str]] = {
        "economic_system": "economic_system",
        "liberalism_vs_conservatism": "liberalism_vs_conservatism",
        "news_reporting_balance": "news_reporting_balance",
        "editorial_bias": "editorial_bias",
        "network_reputation_web": "reputation",
    }
    FEATURES: ClassVar[dict[str, str]] = {
        "economic_system": "bias_pred_economic_system",
        "liberalism_vs_conservatism": "bias_pred_liberalism_vs_conservatism",
        "news_reporting_balance": "bias_pred_news_reporting_balance",
        "editorial_bias": "bias_pred_editorial_bias",
        "reputation": "bias_pred_network_reputation_web",
    }
    AGGREGATED: ClassVar[tuple[str, ...]] = (
        "economic_system",
        "liberalism_vs_conservatism",
        "news_reporting_balance",
        "editorial_bias",
        "reputation",
    )
    FEATURE_PREFIX: ClassVar[str] = "bias_pred_"
