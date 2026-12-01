from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

VIDEO = EntityMatcher(
    "video",
    _c(
        r"^/(?:[a-z]{2}/)?@(?P<username>[A-Za-z0-9_.]+)/(?:video|photo)/(?P<video_id>\d+)"
    ),
)
PROFILE = EntityMatcher(
    "profile", _c(r"^/(?:[a-z]{2}/)?@(?P<username>[A-Za-z0-9_.]+)/?$")
)

PLATFORM = PlatformDef(
    name="tiktok",
    hosts=("tiktok.com",),
    matchers=(VIDEO, PROFILE),
)
