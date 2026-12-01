from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs

from ui.catalog import (
    METHOD_FAMILIES,
    MODEL_PRESETS,
    TARGETS,
    MethodFamily,
    ModelPreset,
    RegressionModels,
    Target,
)


@dataclass(frozen=True, kw_only=True)
class RateRequest:
    source: str
    family: MethodFamily
    targets: tuple[Target, ...]
    preset: ModelPreset
    regressions: Mapping[str, Path]
    save: bool


class RateForm:
    """Unchecked checkboxes are absent from a submission, so the checkboxes'
    defaults (every target, saving on) apply only to a form not yet submitted.
    """

    def __init__(
        self, *, models: RegressionModels, data: Mapping[str, list[str]] | None = None
    ) -> None:
        self.models = models
        submitted = data is not None
        data = data or {}
        self.source = self._first(data=data, name="source").strip()
        self.family = self._first(data=data, name="family", default="multistage")
        self.targets = data.get("target", []) if submitted else list(TARGETS)
        self.preset = self._first(
            data=data, name="preset", default=MODEL_PRESETS[0].model
        )
        self.regressions = {
            key: self._first(data=data, name=f"regression_{key}") for key in TARGETS
        }
        self.save = "save" in data if submitted else True
        self.errors: list[str] = []

    @classmethod
    def parse(cls, *, body: bytes, models: RegressionModels) -> RateForm:
        return cls(
            models=models, data=parse_qs(body.decode("utf-8"), keep_blank_values=True)
        )

    def validate(self) -> RateRequest | None:
        family = METHOD_FAMILIES.get(self.family)
        preset = next((p for p in MODEL_PRESETS if p.model == self.preset), None)
        targets = tuple(TARGETS[key] for key in TARGETS if key in self.targets)
        if not self.source:
            self.errors.append("Enter a source URL or domain.")
        if not targets:
            self.errors.append("Choose at least one target.")
        if family is None:
            self.errors.append("Choose a method.")
        if preset is None:
            self.errors.append("Choose a model.")
        regressions = {}
        if family is not None and family.takes_regression:
            for target in targets:
                name = self.regressions[target.key]
                if not name:
                    continue
                if name in self.models.for_target(target):
                    regressions[target.key] = self.models.path(name)
                else:
                    self.errors.append(f"Unknown {target.key} regression {name!r}.")
        if self.errors:
            return None
        return RateRequest(
            source=self.source,
            family=family,
            targets=targets,
            preset=preset,
            regressions=regressions,
            save=self.save,
        )

    @staticmethod
    def _first(*, data: Mapping[str, list[str]], name: str, default: str = "") -> str:
        values = data.get(name)
        return values[0] if values else default
