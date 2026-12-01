from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from ace.credibility_estimation import ProviderName
from ace.credibility_estimation.methods.baselines.direct_rating import (
    BIAS as BIAS_AXIS,
)
from ace.credibility_estimation.methods.baselines.direct_rating import (
    FACTUALITY as FACTUALITY_AXIS,
)
from ace.credibility_estimation.methods.baselines.direct_rating import Axis
from ace.credibility_estimation.methods.models import (
    Bias5Bin,
    BiasRating,
    DimensionRating,
    Factuality6Bin,
    FactualityRating,
)
from ace.credibility_estimation.methods.registry import MethodName
from ace.db import database
from ace.env import REPO_ROOT
from ace.scoring import Scaler
from ace.scoring.types import Binning

MODELS_DIR = REPO_ROOT / "models"
SCALER = Scaler()


@dataclass(frozen=True, kw_only=True)
class Target:
    key: str
    title: str
    icon: str
    scale: str
    axis: Axis
    table: database.TargetRatingTable
    rating: type[DimensionRating]
    binnings: tuple[Binning, ...]
    levels: type[StrEnum]
    level: Callable[[float | None, Binning], StrEnum | None]

    @property
    def scale_range(self) -> tuple[float, float]:
        return self.axis.min, self.axis.max

    def label(self, score: float | None) -> StrEnum | None:
        return self.level(score, self.binnings[0])

    def labels(self, score: float | None) -> dict[Binning, StrEnum | None]:
        return {binning: self.level(score, binning) for binning in self.binnings}


FACTUALITY = Target(
    key="factuality",
    title="Factuality",
    icon="fa-solid fa-clipboard-check",
    scale="0 to 10, lower is more factual",
    axis=FACTUALITY_AXIS,
    table=database.FACTUALITY_RATINGS,
    rating=FactualityRating,
    binnings=("6bin", "3bin"),
    levels=Factuality6Bin,
    level=SCALER.factuality_level,
)
BIAS = Target(
    key="bias",
    title="Bias",
    icon="fa-solid fa-scale-unbalanced",
    scale="-10 to 10, negative is left",
    axis=BIAS_AXIS,
    table=database.BIAS_RATINGS,
    rating=BiasRating,
    binnings=("5bin", "3bin"),
    levels=Bias5Bin,
    level=SCALER.bias_level,
)
TARGETS: dict[str, Target] = {target.key: target for target in (FACTUALITY, BIAS)}


@dataclass(frozen=True, kw_only=True)
class MethodFamily:
    key: str
    title: str
    methods: Mapping[str, MethodName]
    takes_regression: bool = False


METHOD_FAMILIES: dict[str, MethodFamily] = {
    family.key: family
    for family in (
        MethodFamily(
            key="multistage",
            title="Multistage",
            methods={
                "factuality": MethodName.MULTISTAGE_FACTUALITY_METHOD,
                "bias": MethodName.MULTISTAGE_BIAS_METHOD,
            },
            takes_regression=True,
        ),
        MethodFamily(
            key="ad_hoc",
            title="Ad-hoc baseline",
            methods={
                "factuality": MethodName.AD_HOC_FACTUALITY_METHOD,
                "bias": MethodName.AD_HOC_BIAS_METHOD,
            },
        ),
        MethodFamily(
            key="ad_hoc_prompt_only",
            title="Ad-hoc prompt-only baseline",
            methods={
                "factuality": MethodName.AD_HOC_PROMPT_ONLY_FACTUALITY_METHOD,
                "bias": MethodName.AD_HOC_PROMPT_ONLY_BIAS_METHOD,
            },
        ),
    )
}


@dataclass(frozen=True, kw_only=True)
class ModelPreset:
    model: str
    provider: ProviderName
    temperature: float | None


MODEL_PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        model="claude-haiku-5-5", provider=ProviderName.ANTHROPIC, temperature=None
    ),
    ModelPreset(model="gemini-4-argon", provider=ProviderName.GEMINI, temperature=1.0),
    ModelPreset(
        model="gemini-3-flash-preview", provider=ProviderName.GEMINI, temperature=1.0
    ),
    ModelPreset(
        model="gemini-3.8-flash", provider=ProviderName.GEMINI, temperature=1.0
    ),
)


class RegressionModels:
    def __init__(self, directory: Path = MODELS_DIR) -> None:
        self.directory = directory

    def for_target(self, target: Target) -> list[str]:
        return sorted(
            path.name
            for path in self.directory.glob("*.joblib")
            if target.key in path.stem
        )

    def path(self, name: str) -> Path:
        return self.directory / name
