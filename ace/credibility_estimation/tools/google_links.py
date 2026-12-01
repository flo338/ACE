from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlsplit

import aiohttp

logger = logging.getLogger("ace.credibility_estimation.tools.google_links")


class GoogleLinkResolver:
    ENDPOINT = "https://google.serper.dev/resolve"
    MAX_LINKS_PER_REQUEST = 100

    def __init__(
        self,
        *,
        api_key: str | None = None,
        budget_seconds: float = 30.0,
        retry_seconds: float = 5.0,
    ) -> None:
        """Initialise the resolver.

        Args:
            api_key: Serper API key; defaults to ``SERPER_API_KEY``.
            budget_seconds: Wall time one :meth:`resolve` may take in total.
            retry_seconds: Pause between two requests while links are pending.
        """
        self._api_key = api_key or os.getenv("SERPER_API_KEY")
        self.budget_seconds = budget_seconds
        self.retry_seconds = retry_seconds

    @staticmethod
    def is_goto(url: str | None) -> bool:
        if not url:
            return False
        parts = urlsplit(url)
        host = (parts.hostname or "").removeprefix("www.")
        return host.startswith("google.") and parts.path == "/goto"

    async def resolve(self, links: Sequence[str | None]) -> list[str | None]:
        """Replace every ``/goto`` link in *links* with its target, where known.

        Args:
            links: Links in any order; only ``/goto`` links are sent to Serper.

        Returns:
            *links* with each resolved ``/goto`` link replaced, same order.
        """
        resolved = list(links)
        pending = [index for index, link in enumerate(links) if self.is_goto(link)]
        if not pending:
            return resolved
        if not self._api_key:
            logger.warning(
                f"SERPER_API_KEY is not set: {len(pending)} google.com/goto "
                "link(s) stay unresolved."
            )
            return resolved

        start = time.monotonic()
        deadline = start + self.budget_seconds
        total = len(pending)
        while pending and (remaining := deadline - time.monotonic()) > 0:
            size = self.MAX_LINKS_PER_REQUEST
            batches = [pending[i : i + size] for i in range(0, len(pending), size)]
            rounds = await asyncio.gather(
                *(
                    self._round(links=links, batch=batch, timeout=remaining)
                    for batch in batches
                )
            )
            pending, retry = [], False
            for found, left, batch_retry in rounds:
                for index, link in found.items():
                    resolved[index] = link
                pending += left
                retry |= batch_retry
            if not pending or not retry:
                break
            await asyncio.sleep(
                max(0.0, min(self.retry_seconds, deadline - time.monotonic()))
            )

        logger.info(
            f"Resolved {total - len(pending)}/{total} google.com/goto link(s) in "
            f"{time.monotonic() - start:.1f}s."
        )
        return resolved

    async def _round(
        self, links: Sequence[str | None], batch: list[int], timeout: float
    ) -> tuple[dict[int, str], list[int], bool]:
        try:
            answer = await self._request(
                links=[links[index] for index in batch], timeout=timeout
            )
        except TimeoutError:
            return {}, batch, False
        except (aiohttp.ClientError, ValueError) as error:
            logger.warning(f"Serper /resolve failed: {error}")
            return {}, batch, False
        entries = answer.get("organic")
        if not isinstance(entries, list) or len(entries) != len(batch):
            logger.warning(
                f"Serper /resolve answered {len(batch)} link(s) with {answer!r:.300}"
            )
            return {}, batch, False
        found, left = {}, []
        for index, entry in zip(batch, entries):
            link = entry.get("link") if isinstance(entry, dict) else None
            if link and not self.is_goto(link):
                found[index] = link
            else:
                left.append(index)
        return found, left, "retryAfter" in answer

    async def _request(self, links: list[str], timeout: float) -> dict[str, Any]:
        async with (
            aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=timeout)
            ) as session,
            session.post(
                self.ENDPOINT,
                json={"organic": [{"link": link} for link in links]},
                headers={"X-API-KEY": self._api_key},
            ) as response,
        ):
            response.raise_for_status()
            return await response.json()
