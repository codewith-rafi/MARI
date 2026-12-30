"""Finding out which model is behind a hosted name.

DeepSeek moves ``deepseek-flash`` to new weights without renaming it. Its API reply repeats only the name, and the
version (such as ``DeepSeek-V4.1-Flash-1214``) is printed on the pricing page. So the page is read before a run and
again while it goes on.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable

import httpx

from ..config import ModelEndpoint
from ..contracts.base import utc_now
from .records import CampaignError, ModelVersion

PRICING_PAGE = "https://api-docs.deepseek.com/quick_start/pricing"
VersionProbe = Callable[[], Awaitable[ModelVersion]]

_VERSION = re.compile(r"DeepSeek-V\d+(?:\.\d+)*-(?P<family>Flash|Pro)(?:-\d{4})?", re.IGNORECASE)


def find_version(page: str, model: str) -> str | None:
    """The version listed for ``model``. None when the page names no version, or more than one, for its family."""
    family = "flash" if "flash" in model else "pro" if "pro" in model else None
    text = re.sub(r"<[^>]+>", "", page)
    found = {m.group(0).lower(): m.group(0) for m in _VERSION.finditer(text) if m["family"].lower() == family}
    # 'DeepSeek-V4.1-Flash' in running text is the short form of 'DeepSeek-V4.1-Flash-1214'.
    full = [name for key, name in found.items() if not any(o != key and o.startswith(key) for o in found)]
    return full[0] if len(full) == 1 else None


def version_probe(endpoint: ModelEndpoint, stated: str | None = None) -> VersionProbe:
    """``stated`` is what the user typed after looking it up; it wins over the page."""

    async def probe() -> ModelVersion:
        if stated:
            return ModelVersion(name=stated, source="entered by the user", checked_at=utc_now())
        if "deepseek.com" not in endpoint.base_url:
            return ModelVersion(name=endpoint.model, source=f"model name at {endpoint.base_url}", checked_at=utc_now())
        try:
            async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
                reply = await client.get(PRICING_PAGE)
                reply.raise_for_status()
            name = find_version(reply.text, endpoint.model)
        except httpx.HTTPError:
            name = None
        if name is None:
            raise CampaignError(
                f"The current version of {endpoint.model} could not be read from {PRICING_PAGE}. "
                "Open that page, look up the version, and pass it with --model-version."
            )
        return ModelVersion(name=name, source=PRICING_PAGE, checked_at=utc_now())

    return probe
