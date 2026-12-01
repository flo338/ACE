from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from ace.credibility_estimation.messages import Usage

DEFAULT_PRICES_PATH = Path(__file__).with_name("prices.toml")


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token prices (USD) for one model.

    ``cached_input_per_mtok`` defaults to the standard input rate and
    ``thinking_per_mtok`` to the output rate when left unset.
    """

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None
    thinking_per_mtok: float | None = None

    def cost(self, usage: Usage) -> float:
        """USD cost of ``usage`` under this pricing.

        Cached tokens are a subset of ``input_tokens`` billed at the cached
        rate; the remaining input is billed at the standard rate. Thinking
        tokens are billed at the thinking (default output) rate.
        """
        cached_rate = (
            self.cached_input_per_mtok
            if self.cached_input_per_mtok is not None
            else self.input_per_mtok
        )
        thinking_rate = (
            self.thinking_per_mtok
            if self.thinking_per_mtok is not None
            else self.output_per_mtok
        )
        billable_input = max(usage.input_tokens - usage.cached_tokens, 0)
        total = (
            billable_input * self.input_per_mtok
            + usage.cached_tokens * cached_rate
            + usage.output_tokens * self.output_per_mtok
            + usage.thinking_tokens * thinking_rate
        )
        return total / 1_000_000


def _pricing_from_dict(model: str, data: dict[str, object]) -> ModelPricing:
    allowed = {f.name for f in fields(ModelPricing)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(
            f"prices.toml: model {model!r} has unknown key(s) {sorted(unknown)}; "
            f"allowed keys are {sorted(allowed)}"
        )
    try:
        return ModelPricing(**data)
    except TypeError as exc:
        raise ValueError(
            f"prices.toml: model {model!r} is missing a required price ({exc})"
        ) from exc


def load_pricing(path: str | Path | None = None) -> dict[str, ModelPricing]:
    """Load the hand-edited price table (TOML) into ``{model: ModelPricing}``.

    Defaults to the bundled ``prices.toml``. A missing file yields an empty
    table (so cost is simply ``None`` until prices are filled in).
    """
    path = Path(path) if path is not None else DEFAULT_PRICES_PATH
    if not path.exists():
        return {}
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    book: dict[str, ModelPricing] = {}
    for model, data in raw.items():
        if not isinstance(data, dict):
            raise ValueError(
                f"prices.toml: {model!r} must be a model table — a "
                f'["{model}"] header with price keys under it — but it parsed '
                f"as a bare {type(data).__name__}. Check that the model's "
                '["model-name"] header line is not commented out.'
            )
        book[model] = _pricing_from_dict(model, data)
    return book


def pricing_for(model: str, *, path: str | Path | None = None) -> ModelPricing | None:
    return load_pricing(path).get(model)
