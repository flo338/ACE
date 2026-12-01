from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

_USER = r"(?P<username>[A-Za-z0-9_.]+)"

POST = EntityMatcher("post", _c(rf"^/@{_USER}/post/(?P<post_id>[A-Za-z0-9_-]+)"))
SHORT_POST = EntityMatcher("post", _c(r"^/t/(?P<post_id>[A-Za-z0-9_-]+)"))
PROFILE = EntityMatcher("profile", _c(rf"^/@{_USER}(?:/|$)"))

PLATFORM = PlatformDef(
    name="threads",
    hosts=("threads.net", "threads.com"),
    matchers=(POST, SHORT_POST, PROFILE),
)
