from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

_RESERVED = frozenset(
    {
        "about",
        "pricing",
        "features",
        "marketplace",
        "explore",
        "topics",
        "trending",
        "collections",
        "events",
        "sponsors",
        "settings",
        "notifications",
        "new",
        "login",
        "join",
        "logout",
        "search",
        "orgs",
        "organizations",
        "dashboard",
        "issues",
        "pulls",
        "codespaces",
        "apps",
        "contact",
        "site",
        "security",
        "team",
        "enterprise",
        "customer-stories",
        "home",
        "stars",
        "watching",
        "account",
    }
)

_SERVICE_SUBDOMAINS = ("gist.github.com",)
_OWNER = r"(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)"

REPO_SUBPATH = EntityMatcher(
    "repo",
    _c(
        rf"^/{_OWNER}/(?P<repo>[A-Za-z0-9._-]+)/(?:tree|blob|commits?|releases|tags|"
        r"branches|wiki|actions|pulls?|issues|graphs|network|stargazers|forks)(?:/|$)"
    ),
    reject_field="owner",
    reject_values=_RESERVED,
    exclude_hosts=_SERVICE_SUBDOMAINS,
)
REPO = EntityMatcher(
    "repo",
    _c(rf"^/{_OWNER}/(?P<repo>[A-Za-z0-9._-]+)/?$"),
    reject_field="owner",
    reject_values=_RESERVED,
    exclude_hosts=_SERVICE_SUBDOMAINS,
)
USER = EntityMatcher(
    "user",
    _c(r"^/(?P<username>[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)/?$"),
    reject_field="username",
    reject_values=_RESERVED,
    exclude_hosts=_SERVICE_SUBDOMAINS,
)

PLATFORM = PlatformDef(
    name="github",
    hosts=("github.com",),
    matchers=(REPO_SUBPATH, REPO, USER),
)
