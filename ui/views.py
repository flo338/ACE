from __future__ import annotations

import html
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree.ElementTree import Element

import markdown
from fastapi.templating import Jinja2Templates
from markdown.extensions import Extension
from markdown.treeprocessors import Treeprocessor
from markupsafe import Markup

from ace.credibility_estimation.methods.models import CONFIDENCE_SCORES, DimensionRating
from ace.scoring.types import Binning
from ui.catalog import Target

TEMPLATES_DIR = Path(__file__).parent / "templates"
SAFE_SCHEMES = frozenset({"", "http", "https", "mailto"})
CONFIDENCE_LEVELS = {score: level for level, score in CONFIDENCE_SCORES.items()}
HANDLE_ICONS = {
    "facebook_handle": "fa-brands fa-facebook",
    "instagram_handle": "fa-brands fa-instagram",
    "twitter_handle": "fa-brands fa-x-twitter",
    "tiktok_handle": "fa-brands fa-tiktok",
}


@dataclass(frozen=True, kw_only=True)
class MetadataView:
    title: str
    value: str
    icon: str | None = None


@dataclass(frozen=True, kw_only=True)
class DimensionView:
    title: str
    rating: float | None
    confidence: float | None
    explanation: str | None


@dataclass(frozen=True, kw_only=True)
class RatingView:
    target: Target
    score: float | None
    labels: dict[Binning, StrEnum | None]
    metadata: list[MetadataView]
    dimensions: list[DimensionView]

    @classmethod
    def of(cls, *, target: Target, rating: DimensionRating) -> RatingView:
        score = getattr(rating, rating.SCORE)
        return cls(
            target=target,
            score=score,
            labels=target.labels(score),
            metadata=[
                MetadataView(
                    title=name.replace("_", " ").capitalize(),
                    value=value,
                    icon=HANDLE_ICONS.get(name),
                )
                for name in target.table.metadata_fields
                if (value := getattr(rating, name))
            ],
            dimensions=cls._dimensions(target=target, rating=rating),
        )

    @staticmethod
    def _dimensions(*, target: Target, rating: DimensionRating) -> list[DimensionView]:
        dimensions = [
            DimensionView(
                title=title,
                rating=getattr(rating, f"{key}_rating"),
                confidence=getattr(rating, f"{key}_confidence"),
                explanation=getattr(rating, f"{key}_explanation"),
            )
            for key, title in target.table.dimensions.items()
        ]
        if len({replace(d, title="") for d in dimensions}) == 1:
            return [replace(dimensions[0], title="Overall")]
        return dimensions


class _SafeLinks(Treeprocessor):
    def run(self, root: Element) -> None:
        for element in root.iter():
            for attribute in ("href", "src"):
                url = element.get(attribute)
                if url is not None and urlsplit(url).scheme not in SAFE_SCHEMES:
                    del element.attrib[attribute]
            if element.tag == "a" and element.get("href"):
                element.set("target", "_blank")
                element.set("rel", "noopener noreferrer")


class _SafeLinksExtension(Extension):
    def extendMarkdown(self, md: markdown.Markdown) -> None:
        # After the inline patterns (priority 20) have built the links.
        md.treeprocessors.register(_SafeLinks(md), "safe_links", 1)


class Templates(Jinja2Templates):
    def __init__(self) -> None:
        super().__init__(directory=TEMPLATES_DIR)
        self.env.filters.update(
            score=self.score,
            label=self.label,
            confidence=self.confidence,
            usd=self.usd,
            count=self.count,
            percent=self.percent,
            duration=self.duration,
            date=self.date,
            external_url=self.external_url,
            markdown=self.render_markdown,
        )

    @staticmethod
    def score(value: float | None) -> str:
        return "–" if value is None else f"{value:.2f}"

    @staticmethod
    def label(value: StrEnum | str | None) -> str:
        return "–" if not value else str(value).replace("_", " ").capitalize()

    @staticmethod
    def confidence(value: float | None) -> str:
        if value is None:
            return "–"
        level = CONFIDENCE_LEVELS.get(value)
        return (
            f"{value:.2f}"
            if level is None
            else f"{value:.2f} ({level.replace('_', ' ')})"
        )

    @staticmethod
    def count(value: int) -> str:
        return f"{value:,}"

    @staticmethod
    def percent(value: float | None) -> str:
        return "–" if value is None else f"{value:.1%}"

    @staticmethod
    def usd(value: float | None) -> str:
        return "–" if value is None else f"${value:.4f}"

    @staticmethod
    def duration(seconds: float | None) -> str:
        if seconds is None:
            return "–"
        minutes, seconds = divmod(round(seconds), 60)
        return f"{minutes} min {seconds} s" if minutes else f"{seconds} s"

    @staticmethod
    def date(value: str | None) -> str:
        return "–" if not value else value[:16].replace("T", " ")

    @staticmethod
    def external_url(url: str) -> str:
        return url if urlsplit(url).scheme in ("http", "https") else f"https://{url}"

    @staticmethod
    def render_markdown(text: str | None) -> Markup:
        if not text:
            return Markup("")
        return Markup(
            markdown.markdown(
                html.escape(text, quote=False),
                extensions=["sane_lists", _SafeLinksExtension()],
            )
        )
