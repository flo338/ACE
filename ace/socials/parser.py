from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import parse_qs, urlparse

from ace.socials.models import SocialProfile, ParseResult
from ace.socials.platforms import PLATFORMS

_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_EMAIL_RE = re.compile(r"^(?P<email>[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})$")

_REDIRECTORS: tuple[tuple[re.Pattern[str], re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:l|lm|m)\.facebook\.com$"), re.compile(r"^/l\.php$"), "u"),
    (re.compile(r"^l\.instagram\.com$"), re.compile(r"^/?$"), "u"),
    (re.compile(r"^l\.messenger\.com$"), re.compile(r"^/l\.php$"), "u"),
    (re.compile(r"^(?:www\.|m\.)?youtube\.com$"), re.compile(r"^/redirect$"), "q"),
)
_MAX_REDIRECT_DEPTH = 3

SUPPORTED_PLATFORMS: tuple[str, ...] = (
    *dict.fromkeys(p.name for p in PLATFORMS),
    "email",
    "phone",
)


def normalize_url(url: str) -> str:
    """Trim whitespace, prepend ``https://`` when no scheme is present and
    unwrap platform redirect links (``l.facebook.com/l.php?u=…``) to their target.

    ``mailto:`` and ``tel:`` URLs are returned unchanged (apart from trimming).
    """
    url = url.strip()
    if not url:
        return url
    if url.lower().startswith(("mailto:", "tel:")):
        return url
    if not _SCHEME_RE.match(url):
        url = "https://" + url
    return unwrap_redirect(url) or url


def unwrap_redirect(url: str) -> str | None:
    """The web URL a platform redirect link points to, or ``None``.

    Only the shims in :data:`_REDIRECTORS` are unwrapped, nested ones up to
    :data:`_MAX_REDIRECT_DEPTH` deep; the target must itself be an ``http(s)``
    URL. Everything else, including opaque short links, yields ``None``.
    """
    target = None
    current = url
    for _ in range(_MAX_REDIRECT_DEPTH):
        try:
            parsed = urlparse(current)
        except ValueError:
            break
        host = (parsed.hostname or "").lower()
        param = next(
            (
                param
                for host_re, path_re, param in _REDIRECTORS
                if host_re.match(host) and path_re.match(parsed.path or "")
            ),
            None,
        )
        if param is None:
            break
        values = parse_qs(parsed.query).get(param)
        if not values or not values[0].lower().startswith(("http://", "https://")):
            break
        target = current = values[0].strip()
    return target


def _canonical(scheme: str, host: str, path: str, query: str) -> str:
    canonical = f"{scheme}://{host}{path}"
    if query:
        canonical += f"?{query}"
    if canonical.endswith("/") and not canonical.endswith("://"):
        canonical = canonical[:-1]
    return canonical


def _host_in(host: str, hosts: tuple[str, ...]) -> bool:
    return any(host == h or host.endswith("." + h) for h in hosts)


def _parse_contact(url: str, allowed: frozenset[str] | None) -> SocialProfile | None:
    low = url.lower()
    if low.startswith("mailto:"):
        addr = url[len("mailto:") :].split("?", 1)[0].strip()
        if addr and (allowed is None or "email" in allowed):
            return SocialProfile("email", "email", f"mailto:{addr}", email=addr)
        return None
    if low.startswith("tel:"):
        number = url[len("tel:") :].strip()
        if number and (allowed is None or "phone" in allowed):
            return SocialProfile("phone", "phone", f"tel:{number}", phone=number)
        return None
    m = _EMAIL_RE.match(url)
    if m and (allowed is None or "email" in allowed):
        addr = m.group("email")
        return SocialProfile("email", "email", f"mailto:{addr}", email=addr)
    return None


def parse(url: str, *, platforms: Iterable[str] | None = None) -> SocialProfile | None:
    """Parse a single URL into a :class:`SocialProfile`, or ``None``.

    ``None`` is returned for empty input, unrecognised hosts, recognised hosts
    whose path is not a known entity (e.g. a bare domain or a help page), or a
    platform excluded by ``platforms``.
    """
    if not url or not url.strip():
        return None
    allowed = frozenset(platforms) if platforms is not None else None

    contact = _parse_contact(url.strip(), allowed)
    if contact is not None:
        return contact

    normalized = normalize_url(url)
    try:
        parsed = urlparse(normalized)
    except ValueError:
        return None

    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return None

    scheme = (parsed.scheme or "https").lower()
    if scheme not in ("http", "https"):
        return None

    path = parsed.path or ""
    path_query = path + (f"?{parsed.query}" if parsed.query else "")

    for platform in PLATFORMS:
        if allowed is not None and platform.name not in allowed:
            continue
        if not _host_in(host, platform.hosts):
            continue
        for matcher in platform.matchers:
            if matcher.hosts is not None and not _host_in(host, matcher.hosts):
                continue
            if matcher.exclude_hosts and _host_in(host, matcher.exclude_hosts):
                continue
            target = path_query if matcher.use_query else path
            m = matcher.pattern.match(target)
            if not m:
                continue
            captured = {k: v for k, v in m.groupdict().items() if v is not None}
            if matcher.reject_field is not None:
                value = (captured.get(matcher.reject_field) or "").lower()
                if value in matcher.reject_values:
                    continue
            return SocialProfile(
                platform=platform.name,
                entity_type=matcher.entity_type,
                url=_canonical(scheme, host, path, parsed.query),
                **captured,
            )
        return None
    return None


def parse_all(
    urls: Iterable[str], *, platforms: Iterable[str] | None = None
) -> ParseResult:
    """Parse many URLs, dropping the ones that don't resolve."""
    profiles = [
        profile
        for url in urls
        if (profile := parse(url, platforms=platforms)) is not None
    ]
    return ParseResult(profiles)


class Extractor:
    """A reusable parser restricted to a fixed set of platforms.

    ``Extractor()`` (no args) accepts every platform; ``Extractor(["twitter"])``
    only returns Twitter matches.
    """

    def __init__(self, platforms: Iterable[str] | None = None):
        self.platforms: frozenset[str] | None = (
            frozenset(platforms) if platforms else None
        )

    def parse(self, url: str) -> SocialProfile | None:
        return parse(url, platforms=self.platforms)

    def parse_all(self, urls: Iterable[str]) -> ParseResult:
        return parse_all(urls, platforms=self.platforms)
