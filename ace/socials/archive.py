from __future__ import annotations

import re


class WebArchive:
    _PATTERNS = (
        re.compile(
            r"^(?:https?://)?(?:web|wayback)\.archive\.org/web/"
            r"(?:[0-9*]+[a-z_]*/)?(?P<target>.+)$",
            re.IGNORECASE,
        ),
        re.compile(
            r"^(?:https?://)?(?:www\.)?archive\.(?:today|ph|is|li|vn|fo|md)/"
            r"(?:\d{4}[\d.-]*/|(?:newest|oldest|timegate)/)?"
            r"(?P<target>(?:https?:/+)?[^/\s]+\.[^/\s]+.*)$",
            re.IGNORECASE,
        ),
    )
    MAX_DEPTH = 3

    @classmethod
    def unwrap(cls, url: str) -> str | None:
        """The archived page's URL, or ``None`` if *url* is no archive link."""
        archived = None
        current = url.strip()
        for _ in range(cls.MAX_DEPTH):
            match = next((m for p in cls._PATTERNS if (m := p.match(current))), None)
            if match is None:
                break
            current = re.sub(
                r"^(https?):/+",
                r"\1://",
                match["target"].rstrip("*"),
                flags=re.IGNORECASE,
            )
            archived = current
        return archived


def unwrap_archive(url: str) -> str | None:
    """The page a web-archive link archived, or ``None`` (see :class:`WebArchive`)."""
    return WebArchive.unwrap(url)
