from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

SHORT_VIDEO = EntityMatcher(
    "video",
    _c(r"^/(?P<video_id>[A-Za-z0-9_-]{6,})$"),
    hosts=("youtu.be",),
)
WATCH = EntityMatcher(
    "video",
    _c(r"^/watch\?(?:[^&]*&)*v=(?P<video_id>[A-Za-z0-9_-]+)"),
    use_query=True,
)
SHORTS = EntityMatcher("video", _c(r"^/shorts/(?P<video_id>[A-Za-z0-9_-]+)"))
LIVE = EntityMatcher("video", _c(r"^/live/(?P<video_id>[A-Za-z0-9_-]+)"))
EMBED = EntityMatcher("video", _c(r"^/embed/(?P<video_id>[A-Za-z0-9_-]+)"))
CHANNEL_ID = EntityMatcher("channel", _c(r"^/channel/(?P<channel_id>UC[A-Za-z0-9_-]+)"))
USER = EntityMatcher("channel", _c(r"^/user/(?P<username>[A-Za-z0-9_-]+)"))
CUSTOM = EntityMatcher("channel", _c(r"^/c/(?P<username>[A-Za-z0-9_.%-]+)"))
HANDLE = EntityMatcher("channel", _c(r"^/@(?P<username>[A-Za-z0-9_.-]+)"))

PLATFORM = PlatformDef(
    name="youtube",
    hosts=("youtube.com", "youtu.be"),
    matchers=(
        SHORT_VIDEO,
        WATCH,
        SHORTS,
        LIVE,
        EMBED,
        CHANNEL_ID,
        USER,
        CUSTOM,
        HANDLE,
    ),
)
