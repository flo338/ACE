from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

KNOWN_MASTODON_DOMAINS: tuple[str, ...] = (
    "mastodon.social",
    "mastodon.online",
    "mastodon.world",
    "mstdn.social",
    "fosstodon.org",
    "infosec.exchange",
    "hachyderm.io",
    "techhub.social",
    "mas.to",
    "universeodon.com",
    "journa.host",
    "sigmoid.social",
    "chaos.social",
    "ruhr.social",
    "mastodon.scot",
    "mstdn.ca",
    "mastodon.ie",
    "mastodon.nl",
    "aus.social",
    "troet.cafe",
    "social.tchncs.de",
    "mastodon.gamedev.place",
    "indieweb.social",
    "toot.community",
    "newsie.social",
    "mastodonapp.uk",
)

STATUS = EntityMatcher(
    "status", _c(r"^/@(?P<username>[A-Za-z0-9_]+)/(?P<status_id>\d+)")
)
PROFILE = EntityMatcher("profile", _c(r"^/@(?P<username>[A-Za-z0-9_]+)/?$"))
PROFILE_UI = EntityMatcher(
    "profile", _c(r"^/(?:web|deck)/@(?P<username>[A-Za-z0-9_]+)")
)
PROFILE_USERS = EntityMatcher("profile", _c(r"^/users/(?P<username>[A-Za-z0-9_]+)"))

PLATFORM = PlatformDef(
    name="mastodon",
    hosts=KNOWN_MASTODON_DOMAINS,
    matchers=(STATUS, PROFILE, PROFILE_UI, PROFILE_USERS),
)
