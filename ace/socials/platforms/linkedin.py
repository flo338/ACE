from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

COMPANY = EntityMatcher("company", _c(r"^/company/(?P<company>[A-Za-z0-9_-]+)"))
SCHOOL = EntityMatcher("company", _c(r"^/school/(?P<company>[A-Za-z0-9_-]+)"))
PROFILE_IN = EntityMatcher("profile", _c(r"^/in/(?P<username>[A-Za-z0-9_%-]+)"))
PROFILE_PUB = EntityMatcher("profile", _c(r"^/pub/(?P<username>[A-Za-z0-9_%-]+)"))
POST_OWNED = EntityMatcher(
    "post", _c(r"^/posts/(?P<username>[A-Za-z0-9%-]+)_(?P<post_id>[A-Za-z0-9_-]+)")
)
POST = EntityMatcher("post", _c(r"^/posts/(?P<post_id>[A-Za-z0-9_-]+)"))
POST_ACTIVITY = EntityMatcher(
    "post", _c(r"^/feed/update/urn:li:activity:(?P<post_id>\d+)")
)
_SHORT_HOSTS = ("lnkd.in",)
SHORT = EntityMatcher(
    "post", _c(r"^/(?P<post_id>[A-Za-z0-9_-]+)/?$"), hosts=_SHORT_HOSTS
)

PLATFORM = PlatformDef(
    name="linkedin",
    hosts=("linkedin.com", *_SHORT_HOSTS),
    matchers=(
        SHORT,
        COMPANY,
        SCHOOL,
        PROFILE_IN,
        PROFILE_PUB,
        POST_OWNED,
        POST,
        POST_ACTIVITY,
    ),
)
