from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EntityMatcher:
    entity_type: str
    pattern: re.Pattern[str]
    use_query: bool = False
    # If the captured ``reject_field`` value (lowercased) is in ``reject_values``,
    # the match is discarded (e.g. ``/home`` is not a Twitter profile).
    reject_field: str | None = None
    reject_values: frozenset[str] = field(default_factory=frozenset)
    # Restrict this matcher to specific hosts of its platform (e.g. the bare-id
    # video matcher applies to youtu.be only). ``None`` means all the platform's
    # hosts.
    hosts: tuple[str, ...] | None = None
    # Skip this matcher on these hosts (e.g. the GitHub user/repo matchers must
    # not apply to the ``gist.github.com`` service subdomain). A host matches by
    # equality or dotted-suffix, like ``hosts``.
    exclude_hosts: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlatformDef:
    name: str
    hosts: tuple[str, ...]
    matchers: tuple[EntityMatcher, ...]


def compile_path(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)
