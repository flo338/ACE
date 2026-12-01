from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

_RESERVED = frozenset(
    {
        "home",
        "explore",
        "search",
        "settings",
        "notifications",
        "messages",
        "i",
        "tos",
        "privacy",
        "intent",
        "share",
        "hashtag",
        "compose",
        "login",
        "signup",
        "about",
        "account",
        "logout",
        "session",
    }
)

_SHORT_HOSTS = ("t.co",)
_USER = r"(?P<username>[A-Za-z0-9_]{1,15})"

SHORT = EntityMatcher("post", _c(r"^/(?P<post_id>[A-Za-z0-9]+)/?$"), hosts=_SHORT_HOSTS)
I_STATUS = EntityMatcher("status", _c(r"^/i/(?:web/)?status(?:es)?/(?P<status_id>\d+)"))
I_PAGE = EntityMatcher(
    "post",
    _c(
        r"^/i/(?:trending|spaces|broadcasts|communities|topics|events)/"
        r"(?P<post_id>[A-Za-z0-9_-]+)"
    ),
)
STATUS = EntityMatcher(
    "status",
    _c(rf"^/@?{_USER}/status(?:es)?/(?P<status_id>\d+)"),
    reject_field="username",
    reject_values=_RESERVED,
)
PROFILE_SUBPATH = EntityMatcher(
    "profile",
    _c(
        rf"^/@?{_USER}/(?:with_replies|media|likes|highlights|lists|following|"
        r"followers|photo|header_photo)(?:/|$)"
    ),
    reject_field="username",
    reject_values=_RESERVED,
)
PROFILE = EntityMatcher(
    "profile",
    _c(rf"^/@?{_USER}/?$"),
    reject_field="username",
    reject_values=_RESERVED,
    exclude_hosts=_SHORT_HOSTS,
)

PLATFORM = PlatformDef(
    name="twitter",
    hosts=("twitter.com", "x.com", *_SHORT_HOSTS),
    matchers=(SHORT, I_STATUS, I_PAGE, STATUS, PROFILE_SUBPATH, PROFILE),
)
