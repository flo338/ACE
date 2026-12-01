from __future__ import annotations

from dataclasses import dataclass

from ace.socials.archive import WebArchive
from ace.socials.models import SocialProfile
from ace.socials.parser import _SCHEME_RE, unwrap_redirect
from ace.socials.platforms import platform_for_domain
from ace.socials.url import ParsedURL, parse_url

_CONTACTS = frozenset({"email", "phone"})

PROFILE_URLS: dict[tuple[str, str], str] = {
    ("facebook", "username"): "https://www.facebook.com/{}",
    ("facebook", "user_id"): "https://www.facebook.com/profile.php?id={}",
    ("facebook", "group_id"): "https://www.facebook.com/groups/{}",
    ("twitter", "username"): "https://x.com/{}",
    ("instagram", "username"): "https://www.instagram.com/{}/",
    ("tiktok", "username"): "https://www.tiktok.com/@{}",
    ("threads", "username"): "https://www.threads.net/@{}",
    ("telegram", "username"): "https://t.me/{}",
    ("youtube", "username"): "https://www.youtube.com/@{}",
    ("youtube", "channel_id"): "https://www.youtube.com/channel/{}",
    ("reddit", "username"): "https://www.reddit.com/user/{}",
    ("reddit", "subreddit"): "https://www.reddit.com/r/{}",
    ("linkedin", "username"): "https://www.linkedin.com/in/{}",
    ("linkedin", "company"): "https://www.linkedin.com/company/{}",
    ("bluesky", "username"): "https://bsky.app/profile/{}",
    ("pinterest", "username"): "https://www.pinterest.com/{}",
    ("snapchat", "username"): "https://www.snapchat.com/add/{}",
    ("github", "owner"): "https://github.com/{}",
    ("github", "username"): "https://github.com/{}",
}


def profile_url(
    platform: str, *, key_field: str | None, handle: str | None
) -> str | None:
    """The canonical URL of the account *handle* keys on *platform*, or ``None``.

    ``None`` when there is no handle or the platform has no fixed profile URL
    form for that kind of key (Mastodon instances, for example).
    """
    template = PROFILE_URLS.get((platform, key_field or ""))
    return template.format(handle) if template and handle else None


@dataclass(frozen=True)
class FathomedUrl:
    """What :func:`fathom` found out about one URL.

    ``target`` is the URL that was actually analysed: the input with a scheme,
    its web-archive wrapper and redirect shim removed. ``platform`` is set for
    any URL on a social platform's domain, also a content page that names no
    account.
    """

    url: str
    target: str
    archived_url: str | None
    redirect_target: str | None
    parsed: ParsedURL | None
    platform: str | None
    profile: SocialProfile | None
    handle: str | None
    profile_url: str | None

    @property
    def ok(self) -> bool:
        """Whether the target could be parsed at all."""
        return self.parsed is not None

    @property
    def host(self) -> str:
        return self.parsed.host if self.parsed else ""

    @property
    def registered_domain(self) -> str:
        return self.parsed.registered_domain if self.parsed else ""

    @property
    def subdomain(self) -> str:
        return self.parsed.subdomain if self.parsed else ""

    @property
    def domain(self) -> str:
        return self.parsed.domain if self.parsed else ""

    @property
    def suffix(self) -> str:
        return self.parsed.suffix if self.parsed else ""

    @property
    def path(self) -> str:
        return self.parsed.path if self.parsed else ""

    @property
    def query(self) -> str:
        return self.parsed.query if self.parsed else ""

    @property
    def on_platform(self) -> bool:
        return self.platform is not None

    @property
    def is_social(self) -> bool:
        return self.profile is not None

    @property
    def entity_type(self) -> str | None:
        return self.profile.entity_type if self.profile else None

    @property
    def has_owner(self) -> bool:
        return self.handle is not None

    def to_dict(self) -> dict[str, object]:
        """The populated fields, with the parsed structure nested under ``parsed``."""
        out: dict[str, object] = {"url": self.url, "target": self.target}
        for key in (
            "archived_url",
            "redirect_target",
            "platform",
            "handle",
            "profile_url",
        ):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.profile:
            out["entity_type"] = self.profile.entity_type
        if self.parsed:
            out["parsed"] = self.parsed.to_dict()
        return out


def fathom(url: str) -> FathomedUrl:
    """Analyse *url* (see :class:`FathomedUrl`); ``parsed`` is ``None`` when unparseable."""
    raw = (url or "").strip()
    archived = WebArchive.unwrap(raw) if raw else None
    base = archived or raw
    if (
        base
        and not base.lower().startswith(("mailto:", "tel:"))
        and not _SCHEME_RE.match(base)
    ):
        base = "https://" + base
    redirect = unwrap_redirect(base) if base else None
    target = redirect or base
    parsed = parse_url(target) if target else None
    profile = parsed.social if parsed else None
    platform = None
    if parsed and parsed.platform not in _CONTACTS:
        platform = parsed.platform or platform_for_domain(
            parsed.registered_domain or ""
        )
    key = profile.account_key if profile else None
    handle = key.lower() if key else None
    return FathomedUrl(
        url=raw,
        target=target,
        archived_url=archived,
        redirect_target=redirect,
        parsed=parsed,
        platform=platform,
        profile=profile,
        handle=handle,
        profile_url=profile_url(platform, key_field=profile.key_field, handle=handle)
        if profile and platform
        else None,
    )
