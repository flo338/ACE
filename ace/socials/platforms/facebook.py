from __future__ import annotations

from ace.socials.platforms.base import EntityMatcher, PlatformDef, compile_path as _c

_RESERVED = frozenset(
    {
        "groups",
        "profile.php",
        "pages",
        "watch",
        "marketplace",
        "events",
        "gaming",
        "help",
        "login",
        "recover",
        "sharer",
        "story.php",
        "photo.php",
        "permalink.php",
        "pg",
        "public",
        "bookmarks",
        "friends",
        "settings",
        "policies",
        "legal",
        "business",
        "ads",
        "reel",
        "reels",
        "share",
        "photo",
        "photos",
        "video",
        "videos",
        "posts",
        "stories",
        "story",
        "live",
        "search",
        "media",
        "notes",
        "messages",
        "privacy",
        "tr",
        "people",
        "hashtag",
        "dialog",
        "plugins",
        "places",
        "home",
        "l",
        "flx",
        "terms",
        "policy",
        "notifications",
        "about",
    }
)

_SHORT_HOSTS = ("fb.watch", "fb.me")
_OWNER_IN_QUERY = r"(?=(?:[^&]*&)*id=(?P<user_id>\d+)(?:&|$))"

SHORT = EntityMatcher(
    "post", _c(r"^/(?P<post_id>[A-Za-z0-9_-]+)/?$"), hosts=_SHORT_HOSTS
)
GROUP = EntityMatcher("group", _c(r"^/groups/(?P<group_id>[A-Za-z0-9.]+)"))
PROFILE_BY_ID = EntityMatcher(
    "profile",
    _c(r"^/profile\.php\?(?:[^&]*&)*id=(?P<user_id>\d+)"),
    use_query=True,
)
PROFILE_PEOPLE = EntityMatcher(
    "profile",
    _c(r"^/people/(?P<username>[^/]+)/(?P<user_id>\d+)"),
)
PROFILE_PAGES = EntityMatcher(
    "profile",
    _c(r"^/pages/(?:[^/]+/)?(?P<username>[^/]+)/(?P<user_id>\d+)"),
)
PROFILE_PG = EntityMatcher(
    "profile",
    _c(r"^/pg/(?P<username>[A-Za-z0-9.-]+)"),
)
PROFILE_P = EntityMatcher(
    "profile",
    _c(r"^/p/(?P<username>[A-Za-z0-9.-]+)"),
)
PHOTO_OWNED = EntityMatcher(
    "post", _c(r"^/photo(?:\.php)?/?\?" + _OWNER_IN_QUERY), use_query=True
)
SCRIPT_OWNED = EntityMatcher(
    "post", _c(r"^/(?:permalink|story)\.php\?" + _OWNER_IN_QUERY), use_query=True
)
STORIES = EntityMatcher(
    "post", _c(r"^/stories/(?P<user_id>\d+)/(?P<post_id>[A-Za-z0-9_=-]+)")
)
PHOTO = EntityMatcher(
    "post",
    _c(r"^/photo(?:\.php)?/?\?(?:[^&]*&)*fbid=(?P<post_id>\d+)"),
    use_query=True,
)
SCRIPT = EntityMatcher("post", _c(r"^/(?:permalink|story)\.php(?:\?|$)"))
WATCH = EntityMatcher(
    "video",
    _c(r"^/watch(?:/live)?/?\?(?:[^&]*&)*v=(?P<video_id>\d+)"),
    use_query=True,
)
VIDEO_PHP = EntityMatcher(
    "video", _c(r"^/video\.php\?(?:[^&]*&)*v=(?P<video_id>\d+)"), use_query=True
)
REEL = EntityMatcher("video", _c(r"^/reel/(?P<video_id>\d+)"))
SHARE = EntityMatcher("post", _c(r"^/share/(?:[prv]/)?(?P<post_id>[A-Za-z0-9_-]+)"))
POST = EntityMatcher(
    "post",
    _c(
        r"^/(?P<username>[A-Za-z0-9.-]+)/(?:posts|videos|photos|reels)/"
        r"(?P<post_id>[^/?#]+)"
    ),
    reject_field="username",
    reject_values=_RESERVED,
    exclude_hosts=_SHORT_HOSTS,
)
_TABS = (
    "about|timeline|photos|videos|reels|reviews|community|info|services|menu|"
    "shop|live|insights|likes|followers|following|posts"
)
PROFILE_SUBPATH = EntityMatcher(
    "profile",
    _c(rf"^/(?P<username>[A-Za-z0-9.-]+)/(?:{_TABS})/?$"),
    reject_field="username",
    reject_values=_RESERVED,
    exclude_hosts=_SHORT_HOSTS,
)
PROFILE = EntityMatcher(
    "profile",
    _c(r"^/@?(?P<username>(?!.*\.php(?:/|$))[A-Za-z0-9.-]+)/?$"),
    reject_field="username",
    reject_values=_RESERVED,
    exclude_hosts=_SHORT_HOSTS,
)

PLATFORM = PlatformDef(
    name="facebook",
    hosts=("facebook.com", "fb.com", *_SHORT_HOSTS),
    matchers=(
        SHORT,
        GROUP,
        PROFILE_BY_ID,
        PROFILE_PEOPLE,
        PROFILE_PAGES,
        PROFILE_PG,
        PROFILE_P,
        PHOTO_OWNED,
        SCRIPT_OWNED,
        STORIES,
        PHOTO,
        SCRIPT,
        WATCH,
        VIDEO_PHP,
        REEL,
        SHARE,
        POST,
        PROFILE_SUBPATH,
        PROFILE,
    ),
)
