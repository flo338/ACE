from __future__ import annotations

from enum import StrEnum
from typing import Mapping

from ace.credibility_estimation.providers.anthropic import AnthropicProvider
from ace.credibility_estimation.providers.base import LLMProvider, ProviderConfig
from ace.credibility_estimation.providers.gemini import GeminiProvider
from ace.credibility_estimation.providers.openai import OpenAIProvider


class ProviderName(StrEnum):
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


PROVIDERS: Mapping[ProviderName, type[LLMProvider]] = {
    ProviderName.GEMINI: GeminiProvider,
    ProviderName.ANTHROPIC: AnthropicProvider,
    ProviderName.OPENAI: OpenAIProvider,
}


def build_provider(
    name: ProviderName | str,
    config: ProviderConfig,
) -> LLMProvider:
    """Instantiate the registered provider *name* with *config*.

    Args:
        name: Registry key (``ProviderName`` or its string value).
        config: Generation settings; ``config.api_key`` overrides the
            provider's environment variable (``GEMINI_API_KEY`` /
            ``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY``).

    Raises:
        KeyError: If *name* is not registered.
    """
    try:
        key = ProviderName(name)
    except ValueError:
        valid = ", ".join(p.value for p in ProviderName)
        raise KeyError(f"unknown provider {name!r}; valid keys: {valid}") from None
    return PROVIDERS[key](config)
