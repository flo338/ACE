class AgentError(Exception):
    ...


class ProviderError(AgentError):
    """The LLM provider returned an error or an unparseable response."""


class RateLimitError(ProviderError):
    ...


class FatalError(AgentError):
    """A failure no later call can get past, e.g. the search credits are used up.

    Every fail-soft layer lets it through, ``Tool.execute`` and the experiment
    runner included, so a batch stops at once instead of failing every item
    that is left.
    """


class PromptError(AgentError):
    """A prompt could not be found or rendered."""

