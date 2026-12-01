from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

_RESERVED = frozenset(
    {
        "pin",
        "ideas",
        "search",
        "today",
        "business",
        "settings",
        "news_hub",
        "_created",
        "_saved",
        "categories",
    }
)

PIN = EntityMatcher("pin", _c(r"^/pin/(?P<pin_id>\d+)"))
PROFILE = EntityMatcher(
    "profile",
    _c(r"^/(?P<username>[A-Za-z0-9_-]+)/?$"),
    reject_field="username",
    reject_values=_RESERVED,
)

PLATFORM = PlatformDef(
    name="pinterest",
    hosts=(
        "pinterest.com",
        "pinterest.co.uk",
        "pinterest.de",
        "pinterest.fr",
        "pinterest.ca",
        "pinterest.com.au",
        "pinterest.at",
        "pinterest.ch",
        "pinterest.cl",
        "pinterest.dk",
        "pinterest.es",
        "pinterest.ie",
        "pinterest.it",
        "pinterest.jp",
        "pinterest.nz",
        "pinterest.ph",
        "pinterest.pt",
        "pinterest.ru",
        "pinterest.se",
        "pinterest.info",
        "pinterest.co.kr",
        "pinterest.com.mx",
        "pinterest.com.br",
    ),
    matchers=(PIN, PROFILE),
)
