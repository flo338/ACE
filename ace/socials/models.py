from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Iterator

CAPTURE_FIELDS: tuple[str, ...] = (
    "username",
    "user_id",
    "owner",
    "repo",
    "channel_id",
    "video_id",
    "status_id",
    "post_id",
    "company",
    "group_id",
    "pin_id",
    "subreddit",
    "invite",
    "email",
    "phone",
)


_KEY_FIELDS = (
    "username",
    "owner",
    "company",
    "subreddit",
    "user_id",
    "group_id",
    "channel_id",
)


@dataclass(frozen=True)
class SocialProfile:
    platform: str
    entity_type: str
    url: str

    username: str | None = None
    user_id: str | None = None
    owner: str | None = None
    repo: str | None = None
    channel_id: str | None = None
    video_id: str | None = None
    status_id: str | None = None
    post_id: str | None = None
    company: str | None = None
    group_id: str | None = None
    pin_id: str | None = None
    subreddit: str | None = None
    invite: str | None = None
    email: str | None = None
    phone: str | None = None

    @property
    def handle(self) -> str | None:
        return (
            self.username
            or self.owner
            or self.company
            or self.subreddit
            or self.user_id
        )

    @property
    def account_key(self) -> str | None:
        """The owning-account identity, for use as a stable lookup key.

        Like :attr:`handle` but also falling back to the numeric/id identities
        (``group_id``, ``channel_id``) so a Facebook group or an id-form YouTube
        channel still resolves to *one* key. Returns ``None`` for entities that
        name no account — a content permalink with no owner in the URL (a bare
        post/video/pin/reel/tv/status), an invite link, or a contact.
        """
        return self.handle or self.group_id or self.channel_id

    @property
    def key_field(self) -> str | None:
        """The capture field :attr:`account_key` was taken from, or ``None``."""
        for name in _KEY_FIELDS:
            if getattr(self, name):
                return name
        return None

    def to_dict(self) -> dict[str, str]:
        """Return platform/entity_type/url plus every populated capture field."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def __str__(self) -> str:
        extra = self.handle or self.to_dict()
        return f"{self.platform}:{self.entity_type}({extra})"


_BASE_FIELDS = frozenset({"platform", "entity_type", "url"})
assert set(CAPTURE_FIELDS) == {f.name for f in fields(SocialProfile)} - _BASE_FIELDS


@dataclass
class ParseResult:
    profiles: list[SocialProfile]

    def all(self) -> list[SocialProfile]:
        """All successfully parsed profiles, in input order."""
        return list(self.profiles)

    def by_platform(self) -> dict[str, list[SocialProfile]]:
        """Group profiles by ``platform`` (insertion-ordered)."""
        grouped: dict[str, list[SocialProfile]] = {}
        for profile in self.profiles:
            grouped.setdefault(profile.platform, []).append(profile)
        return grouped

    def by_type(self) -> dict[str, list[SocialProfile]]:
        """Group profiles by ``entity_type`` (insertion-ordered)."""
        grouped: dict[str, list[SocialProfile]] = {}
        for profile in self.profiles:
            grouped.setdefault(profile.entity_type, []).append(profile)
        return grouped

    def __iter__(self) -> Iterator[SocialProfile]:
        return iter(self.profiles)

    def __len__(self) -> int:
        return len(self.profiles)

    def __bool__(self) -> bool:
        return bool(self.profiles)
