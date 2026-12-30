"""Shared building blocks: identifiers, geometry and the strict base model."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

SCHEMA_VERSION = "1.0"

# Identifiers contain only [A-Za-z0-9-] so that each one is also a valid Windows file name,
# a URL path segment and an MCP resource URI segment.
_SLUG = r"[A-Za-z0-9]+"
PaperId = Annotated[str, StringConstraints(pattern=rf"^{_SLUG}$", max_length=40)]
ElementId = Annotated[
    str, StringConstraints(pattern=rf"^{_SLUG}-(p\d{{3}}-b\d{{3}}|(fig|tab)-[A-Za-z0-9-]+)$", max_length=80)
]
ChunkId = Annotated[str, StringConstraints(pattern=rf"^{_SLUG}-c\d{{4}}$", max_length=60)]
EvidenceId = Annotated[str, StringConstraints(pattern=r"^ev-[0-9a-f]{16}$")]
ClaimId = Annotated[str, StringConstraints(pattern=r"^cl-[0-9]{3}$")]
EntityId = Annotated[
    str,
    StringConstraints(
        pattern=r"^(paper|author|model|dataset|task|metric|finding):[a-z0-9][a-z0-9._-]*$", max_length=160
    ),
]
EdgeId = Annotated[str, StringConstraints(pattern=r"^ed-[0-9a-f]{16}$")]
SubQuestionId = Annotated[str, StringConstraints(pattern=r"^sq-[0-9]{2}$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Score01 = Annotated[float, Field(ge=0.0, le=1.0)]


def _require_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(UTC)


UtcDatetime = Annotated[datetime, AfterValidator(_require_utc)]


def utc_now() -> datetime:
    return datetime.now(UTC)


class Contract(BaseModel):
    """Base for every shared schema. Unknown fields are errors, so drift between components fails loudly."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class BBox(Contract):
    """Rectangle on the page as shown to a reader: fractions of width/height, origin at the top left."""

    x0: Score01
    y0: Score01
    x1: Score01
    y1: Score01

    @model_validator(mode="after")
    def _ordered(self) -> BBox:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("bbox corners are out of order")
        return self

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


def canonical_json(value: Any) -> str:
    """Stable JSON used for hashing. Pydantic models must be dumped with ``mode='json'`` first."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def short_hash(*parts: Any) -> str:
    return hashlib.sha256(canonical_json(list(parts)).encode()).hexdigest()[:16]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-.")
