from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

_RESERVED = frozenset(
    {
        "p",
        "reel",
        "reels",
        "tv",
        "explore",
        "accounts",
        "stories",
        "direct",
        "about",
        "developer",
        "legal",
        "privacy",
        "api",
    }
)

_USER = r"(?P<username>[A-Za-z0-9_.]+)"

POST = EntityMatcher("post", _c(r"^/p/(?P<post_id>[A-Za-z0-9_-]+)"))
REEL = EntityMatcher("reel", _c(r"^/reels?/(?P<post_id>[A-Za-z0-9_-]+)"))
TV = EntityMatcher("tv", _c(r"^/tv/(?P<post_id>[A-Za-z0-9_-]+)"))
STORY = EntityMatcher(
    "post",
    _c(rf"^/stories/{_USER}/(?P<post_id>\d+)"),
    reject_field="username",
    reject_values=frozenset({"highlights"}),
)
OWNED_POST = EntityMatcher(
    "post",
    _c(rf"^/{_USER}/(?:p|reels?|tv)/(?P<post_id>[A-Za-z0-9_-]+)"),
    reject_field="username",
    reject_values=_RESERVED,
)
PROFILE_SUBPATH = EntityMatcher(
    "profile",
    _c(rf"^/{_USER}/(?:channel|tagged|followers|following|guide|saved|reels)/?$"),
    reject_field="username",
    reject_values=_RESERVED,
)
PROFILE = EntityMatcher(
    "profile",
    _c(rf"^/{_USER}/?$"),
    reject_field="username",
    reject_values=_RESERVED,
)

PLATFORM = PlatformDef(
    name="instagram",
    hosts=("instagram.com",),
    matchers=(POST, REEL, TV, STORY, OWNED_POST, PROFILE_SUBPATH, PROFILE),
)
