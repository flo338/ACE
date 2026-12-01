from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

POST = EntityMatcher(
    "post",
    _c(r"^/profile/@?(?P<username>[A-Za-z0-9_.:-]+)/post/(?P<post_id>[A-Za-z0-9]+)"),
)
PROFILE = EntityMatcher("profile", _c(r"^/profile/@?(?P<username>[A-Za-z0-9_.:-]+)"))

PLATFORM = PlatformDef(
    name="bluesky",
    hosts=("bsky.app",),
    matchers=(POST, PROFILE),
)
