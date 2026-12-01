from __future__ import annotations

from collections.abc import Iterable

from ace.socials.platforms import (
    bluesky,
    facebook,
    github,
    instagram,
    linkedin,
    mastodon,
    pinterest,
    reddit,
    snapchat,
    telegram,
    threads,
    tiktok,
    twitter,
    youtube,
)
from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path
from ace.socials.platforms.mastodon import KNOWN_MASTODON_DOMAINS

PLATFORMS: tuple[PlatformDef, ...] = (
    twitter.PLATFORM,
    facebook.PLATFORM,
    instagram.PLATFORM,
    youtube.PLATFORM,
    tiktok.PLATFORM,
    linkedin.PLATFORM,
    telegram.PLATFORM,
    pinterest.PLATFORM,
    snapchat.PLATFORM,
    threads.PLATFORM,
    bluesky.PLATFORM,
    reddit.PLATFORM,
    github.PLATFORM,
    mastodon.PLATFORM,
)


def platform_for_domain(domain: str) -> str | None:
    """Map a registered domain to its platform name, ignoring any path.

    Coarser than parsing a full URL: answers "is this domain a social platform?"
    The domain must equal a known host or lie below it (``l.facebook.com``), so
    ``twitter.com``/``x.com``/``fb.com``/``t.me``/``pinterest.co.uk`` all resolve
    while a bare suffix (``com``) or an instance's parent domain does not.
    """
    domain = domain.lower().lstrip(".")
    if not domain:
        return None
    for platform in PLATFORMS:
        if _under(domain, platform.hosts):
            return platform.name
    if _under(domain, KNOWN_MASTODON_DOMAINS):
        return "mastodon"
    return None


def _under(domain: str, hosts: Iterable[str]) -> bool:
    return any(domain == host or domain.endswith("." + host) for host in hosts)


def account_handle(platform: str, url: str) -> str | None:
    """The owning-account key for ``platform`` extracted from ``url``, or ``None``.

    Thin wrapper over the regex parser: it parses ``url`` restricted to
    ``platform`` and returns the parsed profile's
    :attr:`~ace.socials.models.SocialProfile.account_key` — the username / page /
    id that *owns* the URL. Returns ``None`` for a bare domain, a content
    permalink that names no account (a post / video / pin / reel / status with no
    owner in the URL), an invite, a share/dialog script, or an unparseable /
    wrong-platform URL.
    """
    from ace.socials.parser import parse

    profile = parse(url, platforms=[platform])
    return profile.account_key if profile else None


__all__ = [
    "PlatformDef",
    "EntityMatcher",
    "compile_path",
    "PLATFORMS",
    "KNOWN_MASTODON_DOMAINS",
    "platform_for_domain",
    "account_handle",
]
