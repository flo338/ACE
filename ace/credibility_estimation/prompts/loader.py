from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jinja2

from ace.credibility_estimation.errors import PromptError

DEFAULT_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


@dataclass(frozen=True)
class Prompt:
    name: str
    template: jinja2.Template

    def render(self, /, **vars: Any) -> str:
        try:
            return self.template.render(**vars)
        except jinja2.UndefinedError as exc:
            raise PromptError(
                f"missing variable in prompt {self.name!r}: {exc}"
            ) from exc


class PromptLoader:
    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root is not None else DEFAULT_TEMPLATES_DIR
        if not self.root.is_dir():
            raise PromptError(f"prompt root does not exist: {self.root}")
        self._env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(str(self.root)),
            undefined=jinja2.StrictUndefined,
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
        )
        self._cache: dict[str, Prompt] = {}

    def load(self, name: str) -> Prompt:
        """Load (and cache) a prompt by name. ``name`` may include or omit ``.md``."""
        key = name if name.endswith(".md") else f"{name}.md"
        if key in self._cache:
            return self._cache[key]
        try:
            template = self._env.get_template(key)
        except jinja2.TemplateNotFound as exc:
            raise PromptError(f"prompt {name!r} not found under {self.root}") from exc
        prompt = Prompt(name=key, template=template)
        self._cache[key] = prompt
        return prompt

    def render(self, name: str, /, **vars: Any) -> str:
        return self.load(name).render(**vars)

    def list_prompts(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.md"))

    def reload(self) -> None:
        self._cache.clear()
        self._env.cache.clear()
