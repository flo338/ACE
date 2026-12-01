from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

PROFILE = EntityMatcher("profile", _c(r"^/(?:add/|@)(?P<username>[A-Za-z0-9_.-]+)"))

PLATFORM = PlatformDef(
    name="snapchat",
    hosts=("snapchat.com",),
    matchers=(PROFILE,),
)
