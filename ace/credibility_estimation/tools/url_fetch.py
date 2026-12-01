from __future__ import annotations

import asyncio
import logging
import time
import weakref
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, ClassVar, Final
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup
from pydantic import BaseModel, Field, field_validator
from scrapemm import retrieve
from scrapemm.common import ScrapingResponse

from ace.credibility_estimation.tools.base import Tool
from ace.credibility_estimation.tools.google_links import GoogleLinkResolver

logger = logging.getLogger("ace.credibility_estimation.tools.url_fetch")


MAX_CONTENT_CHARS = 50_000
MAX_NAVIGATION_LINKS = 200
SCRAPING_METHODS: Final = "auto"
OUTPUT_FORMAT: Final = "markdown"
SCRAPE_TIMEOUT_SECONDS = 180.0
NAVIGATION_HEADING = (
    "\n\n## The following links can be used to navigate the website\n\n"
)
TRACKING_PARAMETERS = frozenset(
    {
        "_ga",
        "_gl",
        "abcmp",
        "acquisitiondata",
        "cmp",
        "cmpid",
        "componenteventparams",
        "dclid",
        "fbclid",
        "gclid",
        "icid",
        "igshid",
        "intcmp",
        "mc_cid",
        "mc_eid",
        "msclkid",
        "ocid",
        "ref_src",
        "refpvid",
        "xtor",
    }
)


@dataclass
class LinkTreeNode:
    path: str
    label: str | None = None
    children: dict[str, LinkTreeNode] = field(default_factory=dict)

    def add(self, *, segments: list[str], label: str) -> None:
        if not segments:
            self.label = self.label or label
            return
        head, *rest = segments
        if head not in self.children:
            joiner = "" if head.startswith("?") else "/"
            path = self.path.rstrip("/") + joiner + head
            self.children[head] = LinkTreeNode(path=path)
        self.children[head].add(segments=rest, label=label)

    def collapsed(self) -> LinkTreeNode:
        node = self
        while node.label is None and len(node.children) == 1:
            (node,) = node.children.values()
        return node

    @property
    def group_label(self) -> str:
        queries_only = all(key.startswith("?") for key in self.children)
        return self.path if queries_only else self.path + "/"

    def lines(self, *, indent: str = "") -> Iterator[str]:
        children = [child.collapsed() for child in self.children.values()]
        for i, child in enumerate(children):
            last = i == len(children) - 1
            branch = "└── " if last else "├── "
            yield f"{indent}{branch}{child.label or child.group_label}"
            yield from child.lines(indent=indent + ("    " if last else "│   "))


class NavigationLinks:
    def __init__(self, *, url: str, full_html: str, stripped_html: str | None) -> None:
        kept = dict(self._anchors(base_url=url, html=stripped_html or ""))
        page = urldefrag(url).url
        self.site = self._site(url)
        self.links: dict[str, str] = {}
        for target, text in self._anchors(base_url=url, html=full_html):
            host = self._site(target)
            on_site = host == self.site or host.endswith("." + self.site)
            if target in kept or target == page or not on_site:
                continue
            if not self.links.get(target):
                self.links[target] = text

    @staticmethod
    def _site(url: str) -> str:
        return urlparse(url).netloc.lower().removeprefix("www.")

    @classmethod
    def _anchors(cls, *, base_url: str, html: str) -> Iterator[tuple[str, str]]:
        for anchor in BeautifulSoup(html, "lxml").find_all("a", href=True):
            target = urldefrag(urljoin(base_url, anchor["href"].strip())).url
            parsed = urlparse(target)
            if parsed.scheme in {"http", "https"}:
                untracked = parsed._replace(query=cls._untracked(query=parsed.query))
                yield untracked.geturl(), anchor.get_text(" ", strip=True)

    @staticmethod
    def _untracked(*, query: str) -> str:
        return "&".join(
            pair
            for pair in query.split("&")
            if pair
            and (key := pair.split("=", 1)[0].lower()) not in TRACKING_PARAMETERS
            and not key.startswith("utm_")
        )

    def trees(self) -> dict[str, LinkTreeNode]:
        roots: dict[str, LinkTreeNode] = {}
        for target, text in list(self.links.items())[:MAX_NAVIGATION_LINKS]:
            parsed = urlparse(target)
            segments = [segment for segment in parsed.path.split("/") if segment]
            shown = parsed.path or "/"
            if parsed.query:
                segments.append(f"?{parsed.query}")
                shown += f"?{parsed.query}"
            origin = f"{parsed.scheme}://{parsed.netloc}"
            root = roots.setdefault(origin, LinkTreeNode(path="/"))
            root.add(
                segments=segments,
                label=f"{shown} — {text}" if text and text != shown else shown,
            )
        return dict(
            sorted(roots.items(), key=lambda item: self._site(item[0]) != self.site)
        )

    def markdown(self) -> str:
        if not self.links:
            return f"{NAVIGATION_HEADING}None: the clutter linked nowhere on this site."
        blocks = []
        for origin, root in self.trees().items():
            head = origin + (root.label if root.label else "/")
            blocks.append("\n".join([head, *root.lines()]))
        section = "\n\n".join(blocks)
        if len(self.links) > MAX_NAVIGATION_LINKS:
            hidden = len(self.links) - MAX_NAVIGATION_LINKS
            section += f"\n\n... [{hidden:,} more links not shown]"
        return (
            f"{NAVIGATION_HEADING}Paths are relative to the origin heading their "
            f"tree.\n\n```text\n{section}\n```"
        )


class UrlFetchTool(Tool):
    name: ClassVar[str] = "url_fetch"
    description: ClassVar[str] = (
        "Fetch the main content of a web page in markdown, ui elements are stripped."
    )
    _semaphores: ClassVar[
        weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]
    ] = weakref.WeakKeyDictionary()
    _max_concurrent_requests: ClassVar[int] = 10

    class Args(BaseModel):
        url: str = Field(..., description="The http(s) URL to fetch.")
        include_navigation_links: bool = Field(
            default=False,
            description=(
                """Set this to True to append all navigational links of the web page to the main content. These links are important to navigate to the pages about page or legal notes, as such pages are usually not linked in the main content.
""".strip()
            ),
        )

        @field_validator("url")
        @classmethod
        def _valid_http_url(cls, v: str) -> str:
            parsed = urlparse(v)
            if parsed.scheme not in {"http", "https"}:
                raise ValueError("only http/https URLs are allowed")
            if not parsed.netloc:
                raise ValueError("url must include a network location")
            return v

    def __init__(
        self,
        *,
        exclude_domains: list[str] | None = None,
        link_resolver: GoogleLinkResolver | None = None,
        timeout: float = SCRAPE_TIMEOUT_SECONDS,
    ) -> None:
        """Initialise the URL-fetch tool.

        Args:
            exclude_domains: Domains that must never be fetched.
            link_resolver: Resolves a ``google.com/goto`` link before it is
                checked against *exclude_domains* and fetched.
            timeout: Seconds one scrape may take, not counting the wait for a
                free fetch slot.
        """
        self._exclude_domains: list[str] = exclude_domains or []
        self._timeout = timeout
        self._link_resolver = link_resolver or GoogleLinkResolver()

    @classmethod
    def _get_semaphore(cls) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        semaphore = cls._semaphores.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(cls._max_concurrent_requests)
            cls._semaphores[loop] = semaphore
        return semaphore

    def _excluded_domain(self, url: str) -> str | None:
        host = urlparse(url).netloc.lower().removeprefix("www.")
        for domain in self._exclude_domains:
            if host == domain.lower() or host.endswith("." + domain.lower()):
                return domain
        return None

    async def _fetch(
        self, url: str, *, strip: bool, navigation_links: bool = False
    ) -> ScrapingResponse:
        async with self._get_semaphore():
            start = time.perf_counter()
            try:
                async with asyncio.timeout(self._timeout):
                    response: ScrapingResponse = await retrieve(
                        url,
                        methods=SCRAPING_METHODS,
                        output_format=OUTPUT_FORMAT,
                        strip=strip,
                        show_progress=False,
                    )
            except TimeoutError as exc:
                raise RuntimeError(
                    f"scrape timed out for {url} after {self._timeout:g}s"
                ) from exc

        if not response.success:
            errors = ", ".join(
                f"{method}: {exc}"
                for method, exc in (response.errors or {}).items()
                if exc is not None
            )
            raise RuntimeError(f"scrape failed for {url}: {errors or 'unknown'}")

        version = "stripped" if strip else "in full"
        details = f"{len(str(response.get())):,} markdown chars"
        if strip:
            details += (
                ", navigation links "
                f"{'included' if navigation_links else 'not included'}"
            )
        logger.info(
            f"Retrieved {url} {version} via {response.method}"
            f"{' from the server cache' if response.from_cache else ''} in "
            f"{time.perf_counter() - start:.1f}s ({details})."
        )
        return response

    async def _run(self, args: UrlFetchTool.Args) -> Any:
        (url,) = await self._link_resolver.resolve(links=[args.url])
        excluded = self._excluded_domain(url)
        if excluded is not None:
            raise RuntimeError(f"fetching {excluded!r} is not allowed")
        response = await self._fetch(
            url=url,
            strip=True,
            navigation_links=args.include_navigation_links,
        )
        content = str(response.get())
        total_chars = len(content)
        if total_chars > MAX_CONTENT_CHARS:
            content = (
                content[:MAX_CONTENT_CHARS]
                + f"\n\n... [truncated: {MAX_CONTENT_CHARS:,} of {total_chars:,} chars shown]"
            )

        if args.include_navigation_links:
            full = await self._fetch(url=url, strip=False)
            if not full.from_cache:
                logger.warning(
                    f"Scraped {url} a second time for its navigation links: "
                    "the server cache missed."
                )
            if full.content.html is None:
                content += (
                    f"{NAVIGATION_HEADING}Unavailable: the scraper returned no HTML."
                )
            else:
                content += NavigationLinks(
                    url=url,
                    full_html=full.content.html,
                    stripped_html=response.content.html,
                ).markdown()

        return {
            "url": url,
            "content": content,
            "method": response.method,
            "total_chars": total_chars,
        }
