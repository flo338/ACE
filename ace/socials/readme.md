# socials

Parse URLs into structured metadata — social-media aware. Pure URL parsing, no
live network requests. One entry point and two layers beneath it:

- **`fathom`** — everything the package knows about a URL, in one call.
- **Social parsing** (`parse`) — *"is this a social profile, and whose?"*
- **General URL parsing** (`parse_url`) — break **any** URL into
  `subdomain` / `domain` / `suffix` / `path` / `query` / …, and attach the
  social profile under `.social` when the URL is social.

Inspired by the [`socials`](https://github.com/lorey/socials) library,
reimplemented under MIT.

## Entry point: `fathom`

`fathom(url)` trims the URL, unwraps a web-archive link (Wayback Machine,
archive.today) and a platform redirect shim (`l.facebook.com/l.php?u=…`),
dissects the resulting *target* into its parts and, when the target lies on a
social platform, names the **owning account** the way the project's
`social_accounts` table keys it (lowercased) plus its canonical profile URL.
It never raises; an unparseable input gives `.ok == False`.

```python
from ace.socials import fathom

f = fathom("https://web.archive.org/web/2024/https://x.com/Reuters/status/1")
f.archived_url  # "https://x.com/Reuters/status/1"  (what was actually analysed: .target)
f.registered_domain, f.path  # "x.com", "/Reuters/status/1"
f.platform, f.entity_type  # "twitter", "status"
f.handle, f.profile_url  # "reuters", "https://x.com/reuters"   (the owner)

fathom("https://www.bbc.co.uk/news").on_platform  # False — an ordinary site
fathom("https://www.youtube.com/watch?v=abc").has_owner  # False — content, owner not in the URL
fathom("https://www.facebook.com/watch").is_social  # False, but .on_platform is True
fathom("l.facebook.com/l.php?u=https%3A%2F%2Fx.com%2Fjack").redirect_target  # "https://x.com/jack"
```

| attribute | meaning |
|---|---|
| `url`, `target` | the input, and the URL analysed after unwrapping and adding a scheme |
| `archived_url`, `redirect_target` | set when the input was a web-archive link / a redirect shim |
| `parsed` | the `ParsedURL` of the target (`None` when unparseable); `host`, `subdomain`, `domain`, `suffix`, `registered_domain`, `path`, `query` are shortcuts onto it |
| `platform`, `on_platform` | the social platform of the target's domain, also for pages that are no profile |
| `profile`, `is_social`, `entity_type` | the recognised `SocialProfile`, if any |
| `handle`, `has_owner`, `profile_url` | the owning account's lookup key and canonical URL (`None` for owner-less content) |

`profile_url(platform, key_field=…, handle=…)` builds the canonical URL on its
own; `unwrap_archive(url)` / `WebArchive` expose the archive unwrapping.

## General URL parsing

`parse_url` decomposes any URL — social or not, `http` or not — into its parts,
using a public-suffix list (via `tldextract`, run against its bundled snapshot,
so still no network call) to split the host correctly:

```python
import socials

u = socials.parse_url("https://blog.example.co.uk/posts/42?ref=rss&page=2#top")
u.scheme  # "https"
u.host  # "blog.example.co.uk"
u.subdomain  # "blog"
u.domain  # "example"          (registrable label, no suffix)
u.suffix  # "co.uk"            (public suffix — not just ".uk")
u.registered_domain  # "example.co.uk"
u.path  # "/posts/42"
u.path_segments  # ("posts", "42")
u.query_params  # {"ref": ["rss"], "page": ["2"]}
u.fragment  # "top"
u.is_social  # False

# When the URL is social, the SocialProfile rides along under .social:
s = socials.parse_url("https://x.com/jack")
s.is_social  # True
s.platform  # "twitter"   (shortcut for s.social.platform)
s.handle  # "jack"      (shortcut for s.social.handle)
s.social  # SocialProfile(platform="twitter", ..., username="jack")

# Non-http, IPs, intranet hosts and contacts all parse too:
socials.parse_url("ftp://files.example.org/pub")  # scheme="ftp", subdomain="files"
socials.parse_url("http://127.0.0.1:8080/health")  # is_ip=True, port=8080
socials.parse_url("mailto:hi@example.co.uk")  # scheme="mailto", domain="example"

socials.parse_url("")  # None  (empty)
socials.parse_url("not a url")  # None  (no usable host)
```

`parse_urls(urls)` parses many and drops the ones that don't resolve. Both take
the same `platforms=` filter as `parse` — it restricts social *recognition*
only; the structural fields are always populated.

## Social parsing usage

```python
import socials

p = socials.parse("https://twitter.com/Reuters")
p.platform  # "twitter"
p.entity_type  # "profile"
p.username  # "Reuters"
p.handle  # "Reuters"  (primary identifier, platform-agnostic)
p.to_dict()  # {"platform": "twitter", "entity_type": "profile", "url": ..., "username": "Reuters"}

socials.parse("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
# SocialProfile(platform="youtube", entity_type="video", video_id="dQw4w9WgXcQ")

socials.parse("https://example.com")  # None  (unknown host)
socials.parse("https://twitter.com/home")  # None  (reserved path, not a profile)
```

Parse many at once and group them:

```python
result = socials.parse_all(
    [
        "https://github.com/torvalds/linux",
        "https://t.me/durov",
        "mailto:hi@example.com",
    ]
)
result.all()  # list[SocialProfile]
result.by_platform()  # {"github": [...], "telegram": [...], "email": [...]}
result.by_type()  # {"repo": [...], "profile": [...], "email": [...]}
```

Restrict to specific platforms with an `Extractor`:

```python
twitter_only = socials.Extractor(["twitter"])
twitter_only.parse("https://github.com/torvalds")  # None
twitter_only.parse("https://x.com/jack")  # SocialProfile(platform="twitter", ...)
```

## What it extracts

`SocialProfile` carries `platform`, `entity_type`, `url`, and whichever capture
fields apply: `username`, `user_id`, `owner`, `repo`, `channel_id`, `video_id`,
`status_id`, `post_id`, `company`, `group_id`, `pin_id`, `subreddit`, `invite`,
`email`, `phone`. Use `.handle` for the primary identifier and `.to_dict()` for
only the populated fields.

## Supported platforms

twitter/x, facebook, instagram, youtube, tiktok, linkedin, telegram, pinterest,
snapchat, threads, bluesky, reddit, github, mastodon (curated instances), plus
`email` (`mailto:`/bare) and `phone` (`tel:`).

Entity types include `profile`, `status`, `post`, `reel`, `video`, `channel`,
`group`, `company`, `pin`, `subreddit`, `user`, `repo`, `invite`, `email`,
`phone`.

## Normalisation

Handles missing scheme (`x.com/jack`), `www.`/`m.`/`mobile.` subdomains, mixed
host case, trailing slashes, query strings, and fragments. `parse` returns
`None` (never raises) for anything it can't classify.
