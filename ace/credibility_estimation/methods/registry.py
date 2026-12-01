from __future__ import annotations

from enum import StrEnum
from typing import Any, Mapping, Protocol

from ace.credibility_estimation.logging import AgentLogger
from ace.credibility_estimation.methods.base import RatingMethod
from ace.credibility_estimation.methods.baselines import (
    AdHocBiasBaseline,
    AdHocFactualityBaseline,
    AdHocPromptOnlyBiasBaseline,
    AdHocPromptOnlyFactualityBaseline,
)
from ace.credibility_estimation.methods.multistage.method_bias import BiasMethod
from ace.credibility_estimation.methods.multistage.method_factuality import (
    FactualityMethod,
)
from ace.credibility_estimation.providers.base import LLMProvider


class MethodName(StrEnum):
    AD_HOC_FACTUALITY_METHOD = "ad_hoc_factuality_method"
    AD_HOC_BIAS_METHOD = "ad_hoc_bias_method"
    AD_HOC_PROMPT_ONLY_FACTUALITY_METHOD = "ad_hoc_prompt_only_factuality_method"
    AD_HOC_PROMPT_ONLY_BIAS_METHOD = "ad_hoc_prompt_only_bias_method"
    MULTISTAGE_FACTUALITY_METHOD = "multistage_factuality_method"
    MULTISTAGE_BIAS_METHOD = "multistage_bias_method"


class MethodBuilder(Protocol):
    def __call__(
        self,
        provider: LLMProvider,
        logger: AgentLogger | None = None,
        max_iterations: int | None = None,
        **options: Any,
    ) -> RatingMethod: ...


METHODS: Mapping[MethodName, MethodBuilder] = {
    MethodName.AD_HOC_FACTUALITY_METHOD: AdHocFactualityBaseline,
    MethodName.AD_HOC_BIAS_METHOD: AdHocBiasBaseline,
    MethodName.AD_HOC_PROMPT_ONLY_FACTUALITY_METHOD: AdHocPromptOnlyFactualityBaseline,
    MethodName.AD_HOC_PROMPT_ONLY_BIAS_METHOD: AdHocPromptOnlyBiasBaseline,
    MethodName.MULTISTAGE_FACTUALITY_METHOD: FactualityMethod.build,
    MethodName.MULTISTAGE_BIAS_METHOD: BiasMethod.build,
}


def build_method(
    name: MethodName,
    provider: LLMProvider,
    logger: AgentLogger | None = None,
    max_iterations: int | None = None,
    model: str | None = None,
) -> RatingMethod:
    """Build the registered method *name*, injecting the provider.

    Args:
        name: The registry key naming the method.
        provider: The LLM provider to inject.
        logger: Per-run agent logger, when the caller wants a run log.
        max_iterations: The tool-call budget of every agent the method runs;
            ``None`` keeps each agent's own.
        model: A regression model the method combines its ratings with (only
            the multistage methods take one); ``None`` for none.

    Returns:
        The constructed method.

    Raises:
        KeyError: If *name* is not registered.
    """
    options = {} if model is None else {"model": model}
    return METHODS[name](
        provider=provider, logger=logger, max_iterations=max_iterations, **options
    )
