from __future__ import annotations

import ipaddress
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import tldextract

from ace.socials.models import SocialProfile
from ace.socials.parser import _EMAIL_RE, normalize_url, parse

# Offline public-suffix extractor: ``suffix_list_urls=()`` disables the live PSL
# fetch, so we rely on the snapshot bundled with tldextract.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())


@dataclass(frozen=True)
class ParsedURL:
    raw: str  # original input, trimmed
    url: str  # canonical form: lowercased host, port kept, no fragment/trailing slash
    scheme: str

    host: str  # full hostname, lowercased ("" for tel:, the mail domain for mailto:)
    subdomain: str
    domain: (
        str  # registrable label without suffix ("example"); the address for IP hosts
    )
    suffix: str  # public suffix ("co.uk", "com") or "" (IPs, intranet hosts)
    registered_domain: (
        str  # domain + suffix ("example.co.uk"), "" when there is no suffix
    )

    port: int | None
    is_ip: bool

    path: str  # "/a/b" ("" for contacts)
    query: str  # raw query string, without leading "?"
    fragment: str

    social: SocialProfile | None = None

    @property
    def path_segments(self) -> tuple[str, ...]:
        """Non-empty path segments, e.g. ``/a/b/`` -> ``("a", "b")``."""
        return tuple(seg for seg in self.path.split("/") if seg)

    @property
    def query_params(self) -> dict[str, list[str]]:
        return parse_qs(self.query) if self.query else {}

    @property
    def is_social(self) -> bool:
        return self.social is not None

    @property
    def platform(self) -> str | None:
        return self.social.platform if self.social else None

    @property
    def entity_type(self) -> str | None:
        return self.social.entity_type if self.social else None

    @property
    def handle(self) -> str | None:
        return self.social.handle if self.social else None

    def to_dict(self) -> dict[str, object]:
        """Compact dict of the populated fields; ``social`` nested when present."""
        out: dict[str, object] = {"url": self.url, "scheme": self.scheme}
        for key in ("host", "subdomain", "domain", "suffix", "registered_domain"):
            value = getattr(self, key)
            if value:
                out[key] = value
        if self.port is not None:
            out["port"] = self.port
        if self.is_ip:
            out["is_ip"] = True
        if self.path:
            out["path"] = self.path
            out["path_segments"] = list(self.path_segments)
        if self.query:
            out["query"] = self.query
            out["query_params"] = self.query_params
        if self.fragment:
            out["fragment"] = self.fragment
        if self.social is not None:
            out["social"] = self.social.to_dict()
        return out

    def __str__(self) -> str:
        tag = (
            f" social={self.social.platform}:{self.social.entity_type}"
            if self.social
            else ""
        )
        return f"ParsedURL({self.url}{tag})"


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _host_parts(host: str) -> tuple[str, str, str, str]:
    if not host or _is_ip(host):
        return "", host, "", ""
    ext = _EXTRACT(host)
    return ext.subdomain, ext.domain, ext.suffix, ext.top_domain_under_public_suffix


def _contact(
    scheme: str, host: str, canonical: str, raw: str, social: SocialProfile | None
) -> ParsedURL:
    subdomain, domain, suffix, registered = _host_parts(host)
    return ParsedURL(
        raw=raw,
        url=canonical,
        scheme=scheme,
        host=host,
        subdomain=subdomain,
        domain=domain,
        suffix=suffix,
        registered_domain=registered,
        port=None,
        is_ip=_is_ip(host) if host else False,
        path="",
        query="",
        fragment="",
        social=social,
    )


def _canonical_url(
    scheme: str, host: str, port: int | None, path: str, query: str
) -> str:
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc += f":{port}"
    canonical = f"{scheme}://{netloc}{path}"
    if query:
        canonical += f"?{query}"
    if canonical.endswith("/") and not canonical.endswith("://"):
        canonical = canonical[:-1]
    return canonical


def parse_url(url: str, *, platforms: Iterable[str] | None = None) -> ParsedURL | None:
    """Parse any URL into a :class:`ParsedURL`, or ``None``.

    Unlike :func:`socials.parse`, this accepts non-social and non-``http`` URLs
    (``ftp://``, intranet hosts, IPs, …) and returns their structural breakdown.
    When the URL *is* a recognised social entity, ``.social`` carries the
    :class:`SocialProfile`; ``platforms`` restricts that recognition exactly as
    in :func:`socials.parse` (it never affects the structural fields).

    ``None`` is returned only for empty input or a host that isn't a usable
    hostname (e.g. one containing whitespace). It never raises.
    """
    if not url or not url.strip():
        return None
    raw = url.strip()
    social = parse(raw, platforms=platforms)

    low = raw.lower()
    if low.startswith("mailto:"):
        addr = raw[len("mailto:") :].split("?", 1)[0].strip()
        return _contact(
            "mailto",
            addr.rsplit("@", 1)[-1].lower() if "@" in addr else "",
            f"mailto:{addr}",
            raw,
            social,
        )
    if low.startswith("tel:"):
        number = raw[len("tel:") :].strip()
        return _contact("tel", "", f"tel:{number}", raw, social)
    email = _EMAIL_RE.match(raw)
    if email:
        addr = email.group("email")
        return _contact(
            "mailto", addr.rsplit("@", 1)[-1].lower(), f"mailto:{addr}", raw, social
        )

    normalized = normalize_url(raw)
    try:
        parsed = urlparse(normalized)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or any(ch.isspace() for ch in host):
        return None
    try:
        port = parsed.port
    except ValueError:
        port = None

    is_ip = _is_ip(host)
    subdomain, domain, suffix, registered = _host_parts(host)
    path = parsed.path or ""
    scheme = (parsed.scheme or "https").lower()
    return ParsedURL(
        raw=raw,
        url=_canonical_url(scheme, host, port, path, parsed.query),
        scheme=scheme,
        host=host,
        subdomain=subdomain,
        domain=domain,
        suffix=suffix,
        registered_domain=registered,
        port=port,
        is_ip=is_ip,
        path=path,
        query=parsed.query,
        fragment=parsed.fragment,
        social=social,
    )


def parse_urls(
    urls: Iterable[str], *, platforms: Iterable[str] | None = None
) -> list[ParsedURL]:
    """Parse many URLs, dropping any that don't resolve to a :class:`ParsedURL`."""
    return [
        result
        for url in urls
        if (result := parse_url(url, platforms=platforms)) is not None
    ]
