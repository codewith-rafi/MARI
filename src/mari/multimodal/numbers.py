"""Comparing printed numbers: 0.81, 81% and .812 can be the same result written three ways."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

_NUMBER = re.compile(
    r"(?<![\w.])(?<![A-Za-z][-/])(?P<sign>-)?(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<scale>\s?(?:million|billion|thousand)\b|[kKMB]\b)?(?P<percent>\s?%)?(?![\w]|\.\d)"
)
_SCALES = {"k": 3, "thousand": 3, "m": 6, "million": 6, "b": 9, "billion": 9}


@dataclass(frozen=True)
class Number:
    value: Decimal
    decimals: int
    percent: bool
    text: str

    @property
    def digits(self) -> int:
        """Significant digits. '0' and '5' are too common for a match to mean anything."""
        return len(self.value.as_tuple().digits) if self.value else 1


def numbers_in(text: str) -> list[Number]:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"(?<=\d)·(?=\d)", ".", text)  # The Lancet's decimal point
    text = re.sub(r"(?<=[\d%)])\s*-\s*(?=[\d.])", " to ", text)  # '0.81-0.89' is a range, not a negative number
    found = []
    for match in _NUMBER.finditer(text):
        value = Decimal(match["digits"].replace(",", ""))
        decimals = max(0, -int(value.as_tuple().exponent))
        if match["scale"]:
            power = _SCALES[match["scale"].strip().lower()]
            value, decimals = value.scaleb(power), decimals - power
        found.append(Number(-value if match["sign"] else value, decimals, bool(match["percent"]), match[0].strip()))
    return found


def same_number(read: Number, printed: Number, *, percent_unit: bool = False, percent_context: bool = False) -> bool:
    """Equal at the coarser of the two precisions. Percent and fraction match only when one is marked as percent.

    ``percent_unit``: the reading came with the unit %. ``percent_context``: the label of the printed number says that
    it is a percentage.
    """
    read_percent = read.percent or percent_unit
    printed_percent = printed.percent or percent_context
    if _equal(read.value, read.decimals, printed.value, printed.decimals):
        # '0.81%' is not 0.81. Only a printed percent sign makes them the same.
        return not (read_percent and not printed_percent and abs(printed.value) <= 1 and printed.decimals >= 1)
    if read_percent and not printed_percent and abs(printed.value) <= 1:
        return _equal(read.value, read.decimals, printed.value * 100, printed.decimals - 2)
    if printed_percent and not read_percent and abs(read.value) <= 1:
        return _equal(read.value * 100, read.decimals - 2, printed.value, printed.decimals)
    return False


def _equal(a: Decimal, a_decimals: int, b: Decimal, b_decimals: int) -> bool:
    if a == b:
        return True
    decimals = min(a_decimals, b_decimals)
    if a_decimals == b_decimals:
        return False
    coarse, fine = (a, b) if a_decimals == decimals else (b, a)
    unit = Decimal(1).scaleb(-decimals)
    # Papers round halves both ways, so both are accepted. Rounding to one digit would match too much.
    if len(coarse.as_tuple().digits) < 2:
        return False
    return coarse in (fine.quantize(unit, ROUND_HALF_UP), fine.quantize(unit, ROUND_HALF_EVEN))


def relative_gap(a: Decimal, b: Decimal) -> float:
    return float(abs(a - b) / max(abs(a), abs(b), Decimal("1e-9")))
