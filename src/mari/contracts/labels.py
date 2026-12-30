"""One spelling for figure and table labels, whatever the publisher prints."""

from __future__ import annotations

import re

_LABEL = re.compile(
    r"^\s*(?P<prefix>supplementary|extended\s+data|appendix)?\s*"
    r"(?P<kind>figure|fig|table|tab|scheme|chart|algorithm|box)s?\b\.?\s*"
    r"(?P<number>[A-Z]{0,2}\.?\s?\d{1,3}|[IVX]{1,5}\b|[A-Z]\b)",
    re.IGNORECASE,
)
_KINDS = {"fig": "Figure", "figure": "Figure", "tab": "Table", "table": "Table"}


def parse_label(text: str) -> str | None:
    """Return 'Figure 2' for 'Fig. 2 | Overview of ...', or None when the text has no label."""
    match = _LABEL.match(text)
    if match is None:
        return None
    raw_kind = match["kind"].lower()
    kind = _KINDS.get(raw_kind, raw_kind.capitalize())
    number = re.sub(r"[\s.]", "", match["number"]).upper()
    prefix = " ".join(match["prefix"].split()).capitalize() + " " if match["prefix"] else ""
    return f"{prefix}{kind} {number}"


def normalise_label(label: str) -> str:
    return parse_label(label) or " ".join(label.split())


_CAPTION_START = re.compile(r"^\s*(?:[.:|]|[-\u2013\u2014]\s|$|[A-Z0-9(\"\u201c\u2018*]|a[,.)]\s)")


def caption_label(text: str) -> str | None:
    """The label if ``text`` is a caption, as opposed to a sentence such as 'Figure 2 shows ...'."""
    match = _LABEL.match(text)
    if match is None or re.match(r"(?:figures|figs|tables)\b", match["kind"] + text[match.end("kind") :][:1], re.I):
        return None
    rest = text[match.end() :]
    if re.match(r"[A-Z][),]*\s+(?:[a-z]|\()", rest):  # "Figure 4D shows", "Figure 2C), respectively"
        return None
    return parse_label(text) if _CAPTION_START.match(rest) else None
