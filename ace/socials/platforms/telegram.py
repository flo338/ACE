from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

_RESERVED = frozenset(
    {
        "s",
        "joinchat",
        "share",
        "iv",
        "addstickers",
        "addtheme",
        "proxy",
        "socks",
        "login",
        "blog",
        "faq",
        "apps",
        "tour",
    }
)

INVITE = EntityMatcher("invite", _c(r"^/(?:joinchat/|\+)(?P<invite>[A-Za-z0-9_-]+)"))
PREVIEW = EntityMatcher("profile", _c(r"^/s/(?P<username>[A-Za-z0-9_]{3,32})"))
POST = EntityMatcher(
    "post",
    _c(r"^/(?P<username>[A-Za-z0-9_]{3,32})/(?P<post_id>\d+)"),
    reject_field="username",
    reject_values=_RESERVED,
)
PROFILE = EntityMatcher(
    "profile",
    _c(r"^/(?P<username>[A-Za-z0-9_]{3,32})/?$"),
    reject_field="username",
    reject_values=_RESERVED,
)

PLATFORM = PlatformDef(
    name="telegram",
    hosts=("t.me", "telegram.me"),
    matchers=(INVITE, PREVIEW, POST, PROFILE),
)
