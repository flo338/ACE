from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

USER = EntityMatcher("user", _c(r"^/(?:user|u)/(?P<username>[A-Za-z0-9_-]+)"))
SUBREDDIT = EntityMatcher("subreddit", _c(r"^/r/(?P<subreddit>[A-Za-z0-9_]+)"))

PLATFORM = PlatformDef(
    name="reddit",
    hosts=("reddit.com",),
    matchers=(USER, SUBREDDIT),
)
