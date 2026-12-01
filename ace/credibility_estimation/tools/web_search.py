from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator
from scrapemm import QuotaExceededError
from scrapemm.search import SerperAnswerBox, SerperQuery, SerperResponse, search

from ace.credibility_estimation.errors import FatalError
from ace.credibility_estimation.tools.base import Tool
from ace.credibility_estimation.tools.google_links import GoogleLinkResolver

logger = logging.getLogger("ace.credibility_estimation.tools.web_search")


class WebSearchTool(Tool):
    """Google search via Serper, sent through the scrapeMM server.

    The Serper API key lives on the scrapeMM server; the search itself never
    goes to Serper from this machine. Only the results' ``google.com/goto``
    links do, to be resolved (see :mod:`.google_links`), since scrapeMM has no
    route for that.

    Once Serper's credits are used up, every later search would fail too, so
    the tool raises a :class:`FatalError` that stops the run.
    """

    name: ClassVar[str] = "web_search"
    description: ClassVar[str] = "Search the web and return the top results."

    class Args(BaseModel):
        query: str = Field(..., description="The search query.")
        return_full_google_answer_box: bool = Field(
            False,
            description="Show the full answer box text instead of only the first 100 characters.",
        )

        @field_validator("query")
        @classmethod
        def _non_empty(cls, v: str) -> str:
            v = v.strip()
            if not v:
                raise ValueError("query must be a non-empty string")
            return v

    def __init__(
        self,
        *,
        exclude_domains: list[str] | None = None,
        link_resolver: GoogleLinkResolver | None = None,
    ) -> None:
        """
        Args:
            exclude_domains: Domains (and their subdomains) left out of every
                search; scrapeMM also drops any result that slips through, and
                this tool any whose ``/goto`` link resolves to one.
            link_resolver: Resolves the results' ``google.com/goto`` links.
        """
        self._exclude_domains: list[str] = exclude_domains or []
        self._link_resolver = link_resolver or GoogleLinkResolver()

    async def _run(self, args: WebSearchTool.Args) -> Any:
        try:
            response = await search(
                SerperQuery(q=args.query, exclude_sites=self._exclude_domains)
            )
        except QuotaExceededError as exc:
            raise FatalError(f"Serper's search credits are used up: {exc}") from exc

        lines = [f"## Search results for: {args.query}\n"]

        answer_box = response.answer_box
        if args.return_full_google_answer_box:
            if not answer_box:
                logger.debug(
                    f"Query '{args.query}' returned no answer box (full answer box requested)."
                )
                return """# Google does not provide an answer box for this query
Try setting return_full_google_answer_box to False to see the top search results instead."""
            lines.append(f"**Answer box:** {self._answer_box_text(answer_box)}\n")
            return "\n".join(lines)

        if answer_box:
            lines.append(f"**Answer box:** {self._answer_box_text(answer_box)[:100]}\n")

        response = await self._resolve_links(response=response)
        hits = response.organic
        logger.debug(
            f"Search successful. Retrieved {len(hits)} organic results for query: '{args.query}'"
        )

        for i, hit in enumerate(hits, 1):
            lines.append(
                f"{i}. **[{hit.title or ''}]({hit.link or ''})**  \n   {hit.snippet or ''}\n"
            )

        if hits:
            lines.append(
                "\n*Reminder: If you want to take a look at one of the results, use the `url_fetch` tool.*"
            )
        else:
            lines.append("Google did not return any results for this query.")

        return "\n".join(lines)

    async def _resolve_links(self, response: SerperResponse) -> SerperResponse:
        """scrapeMM filtered the results by the links Google gave, which a
        ``/goto`` link passes whatever it hides, so the exclusion is applied
        again to the resolved links.
        """
        links = await self._link_resolver.resolve(
            links=[hit.link for hit in response.organic]
        )
        if links == [hit.link for hit in response.organic]:
            return response
        organic = [
            replace(hit, link=link) for hit, link in zip(response.organic, links)
        ]
        filtered = replace(response, organic=organic).without_sites(
            self._exclude_domains
        )
        if dropped := len(organic) - len(filtered.organic):
            logger.info(
                f"Dropped {dropped} result(s) whose google.com/goto link resolved "
                "to an excluded domain."
            )
        return filtered

    @staticmethod
    def _answer_box_text(answer_box: SerperAnswerBox) -> str:
        return answer_box.answer or answer_box.snippet or answer_box.title or ""
