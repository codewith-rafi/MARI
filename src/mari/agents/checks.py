"""Claim checks that need no model."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import IntEnum, StrEnum
from functools import lru_cache

from ..contracts.evidence import EvidenceRecord, ReadingCheck, VisualReading, normalise_for_match
from ..contracts.report import CheckResult, Claim, VerificationCheck

# --- Reading numbers -------------------------------------------------------------------------------------------------

_SCALES = {"hundred": 2, "k": 3, "thousand": 3, "m": 6, "million": 6, "b": 9, "billion": 9, "trillion": 12}
_UNIT_NAMES = {
    "times": ["x", "×", "times", "-?fold"],
    "h": ["h", "hrs?", "hours?"],
    "min": ["min", "mins", "minutes?"],
    "s": ["s", "secs?", "seconds?"],
    "ms": ["ms", "milliseconds?"],
    "day": ["days?"],
    "week": ["weeks?"],
    "month": ["months?"],
    "year": ["y", "yrs?", "years?"],
    "nm": ["nm"],
    "µm": ["[µμu]m"],
    "mm": ["mm"],
    "cm": ["cm"],
    "m": ["m"],
    "km": ["km"],
    "mg": ["mg"],
    "g": ["g"],
    "kg": ["kg"],
    "ml": ["ml"],
    "kb": ["kb"],
    "mb": ["mb"],
    "gb": ["gb"],
    "tb": ["tb"],
    "px": ["px", "pixels?"],
}
_UNITS = "|".join(form for forms in _UNIT_NAMES.values() for form in forms)
# A number that stands alone. Digits inside a name (GPT-4, 5x200, F1) are not values, but 30k, 7B and 3.2x are.
_NUMBER = re.compile(
    r"(?<![\w.^])(?<![A-Za-z][-/])(?P<sign>-)?"
    r"(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?: \d{3})+(?![\d.])|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<power>\s?[x×*]\s?10\^-?\d+|\^-?\d+)?"
    r"(?P<scale>[kKMBb](?!\w)|\s[kMB](?![\w-])|(?:\s(?:hundred|thousand|million|billion|trillion))+\b)?"
    r"(?P<percent>\s?%|\s(?:percent(?:age points?)?)\b)?"
    rf"(?:\s?(?P<unit>(?i:{_UNITS}))(?!\w|\s?\d))?"
    r"(?!\w|\.\d|,\d{3}(?!\d))"
)
_LABEL_BEFORE = re.compile(
    r"\b(?:figures?|figs?\.?|tables?|tabs?\.?|sections?|equations?|eqs?\.?|appendix)\s+"
    r"(?:\d+[a-z]?(?:,| and| to|, and)? ?)*$",
    re.IGNORECASE,
)
_FOOTNOTED = re.compile(r"(?<![\w.])(\d*\.\d+)[a-e](?!\w)")
_PERCENT_HEADER = re.compile(r"[(\[]\s*(?:in )?%\s*[)\]]|, %|\bin %|\bpercent", re.IGNORECASE)
# "81.2 and 79.3%", "81.2/79.3%", "81.2% (79.0 to 83.1)": the sign belongs to every number of the group.
_SAME_GROUP = re.compile(r"[\s,;:/±()\[\]]*(?:(?:and|to|or|vs\.?|versus|ci)\b[\s,;:/±()\[\]]*)*", re.IGNORECASE)

_SMALL = re.findall(
    r"\w+",
    """
    zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
    seventeen eighteen nineteen
    """,
)
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_WORDS = {w: n for n, w in enumerate(_SMALL)} | {w: 10 * n for n, w in enumerate(_TENS, start=2)}
_WORD_NUMBER = re.compile(
    rf"\b(?P<first>{'|'.join(_WORDS)})(?:-(?P<unit>{'|'.join(_SMALL[1:10])}))?"
    r"(?P<scale>(?:\s(?:hundred|thousand|million|billion|trillion))*)(?P<fold>-?fold)?\b",
    re.IGNORECASE,
)
_POINTING_BACK = re.compile(r"\b(?:the|these|those|both|other)\s+$", re.IGNORECASE)
_DECREASE = re.compile(
    r"\b(?:decreas|declin|drop|reduc|fell|fall|lower|less|loss|lost|worse|negativ|below|degrad)", re.IGNORECASE
)

# Words after a value that do not say what was counted: "81.2 on CheXpert", but not "81 patients".
_NOT_COUNTED = frozenset(
    re.findall(
        r"\w+",
        """
    and or to vs versus on in for of at by with from as than while whereas when using compared but is was were are
    respectively points point percentage score scores accuracy auroc auc sensitivity specificity precision recall
    dice performance after before out the among across over under if which that
    """,
    )
)
_CONFIDENCE = re.compile(r"\s*(?:CIs?\b|confidence|credib)", re.IGNORECASE)
_CELL_START, _CELL_END = re.compile(r"(?:^|[|\n±(\[/])\s*$"), re.compile(r"\s*[*†‡]*\s*(?:$|[|\n±(\[/])")
#: Number words up to this one are often counted by the writer: "three datasets" for a list of three names.
_COUNTED_BY_THE_WRITER = 12
#: The largest change that rounding may make, as a part of the value: 85% for 85.05%, but not 0.8 for 0.81.
_ROUNDING = Decimal("0.003")

_PLAIN, _PERCENT = "plain", "percent"
_ONLY_PLAIN, _ONLY_PERCENT, _EITHER = frozenset({_PLAIN}), frozenset({_PERCENT}), frozenset({_PLAIN, _PERCENT})


@dataclass(frozen=True)
class Number:
    value: Decimal
    kinds: frozenset[str]  # both kinds when the text does not say clearly whether it is a percentage
    text: str
    scaled: bool = False
    unit: str | None = None
    counts: bool = False  # it says how many of something there are, so it is not a percentage without its sign
    step: Decimal | None = None  # the last digit that is given
    size: Decimal = Decimal(0)  # tells fractions from percentages. For the 0.4 of 81.2±0.4 it is 81.2
    confidence: bool = False  # the 95% of "95% CI"
    noun: frozenset[str] = frozenset()  # the plural words that follow a count
    cell: bool = False  # it stands alone in a cell of a table
    unsigned: bool = False  # a percentage in the source that may have lost its sign, as in most tables


class Match(IntEnum):
    NONE = 0
    UNSURE = 1  # the same digits, but a sign or a unit is missing: a rule cannot tell, so the model judge decides
    EXACT = 2


def _unit(text: str | None) -> str | None:
    if text is None:
        return None
    return next(u for u, forms in _UNIT_NAMES.items() if re.fullmatch("|".join(forms), text, re.IGNORECASE))


def _noun(after: str) -> frozenset[str]:
    """What a count counts: the words up to the next pause, in the singular."""
    words = []
    for word in re.findall(r"^[\s-]+[A-Za-z-]+|(?<=[A-Za-z])\s[A-Za-z-]+|[^\sA-Za-z-]", after)[:4]:
        word = word.strip(" -").lower()
        if not re.match(r"[a-z]", word) or word in _NOT_COUNTED:
            break
        words.append(word)
    return frozenset(w.removesuffix("s") for w in words)


def _prepare(text: str) -> str:
    """Like ``normalise_for_match``, but it keeps capitals (M is a million, m a metre) and superscripts."""
    text = re.sub(
        r"(?<=10)([⁺⁻]?[⁰¹²³⁴-⁹]+)", lambda m: "^" + unicodedata.normalize("NFKC", m[1]).replace("\u2212", "-"), text
    )
    text = re.sub(r"[⁰¹²³⁴-⁹]+", " ", text)  # footnote marks
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "").replace("\u00b7", ".")  # some journals print 0·81
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"(?<=[\d%)])(?:-|\s-\s)(?=[\d.])", " to ", text)  # 0.79-0.83 is a range, not a negative number


def _scaled(value: Decimal, scale: str) -> Decimal:
    for word in scale.lower().split():
        value = value.scaleb(_SCALES[word])
    return value


def _plain(value: Decimal) -> str:
    return f"{value:f}"


def numbers_in(text: str) -> list[Number]:
    """The values that are written with digits."""
    text = _prepare(text)
    found: list[tuple[Number, int, int]] = []
    for match in _NUMBER.finditer(text):
        if _LABEL_BEFORE.search(text[max(0, match.start() - 40) : match.start()]):
            continue
        value = Decimal(re.sub(r"[, ]", "", match["digits"]))
        shown = _plain(value)
        if power := match["power"]:
            exponent = int(power.rsplit("^", 1)[1])
            value = value.scaleb(exponent) if "10^" in power else value**exponent if abs(exponent) < 30 else value
        if match["scale"]:
            value = _scaled(value, match["scale"])
        if match["sign"]:
            value, shown = -value, f"-{shown}"
        if match["scale"] or match["power"]:
            shown = match[0].strip()
        kinds = _ONLY_PERCENT if match["percent"] else _ONLY_PLAIN
        shown += "%" if match["percent"] and "%" not in shown else ""
        before, after = text[max(0, match.start() - 40) : match.start()], text[match.end() : match.end() + 80]
        digits = match["digits"].partition(".")[2]
        step = Decimal(1).scaleb(-len(digits))
        if not digits and value and value % 1000 == 0 and not match["scale"]:
            step = Decimal(1000)
        if match["scale"]:
            step = _scaled(step, match["scale"])
        counted = re.match(r" ([a-z][a-z-]*)", after)
        previous = found[-1][0].size if found and re.search(r"±\s?$", before) else Decimal(0)
        number = Number(
            value,
            kinds,
            shown,
            scaled=bool(match["scale"]),
            unit=_unit(match["unit"]),
            counts=not match["percent"]
            and bool(
                (counted and counted[1] not in _NOT_COUNTED)
                or re.match(r"\s?\(\s?[\d.]+\s?%", after)
                or re.search(r"\b[nN]\s?=\s?$", before)
            ),
            step=step,
            size=max(abs(value), previous),
            confidence=bool(match["percent"] and _CONFIDENCE.match(after)),
            noun=_noun(after),
            cell=bool(_CELL_START.search(before) and _CELL_END.match(after)),
        )
        found.append((number, match.start(), match.end()))
    for direction in (1, -1):
        order = range(len(found)) if direction == 1 else range(len(found) - 1, -1, -1)
        for here in order:
            there = here - direction
            if not 0 <= there < len(found) or _PERCENT not in found[there][0].kinds or found[here][0].scaled:
                continue
            left, right = sorted((here, there))
            if found[here][0].kinds == _ONLY_PLAIN and _SAME_GROUP.fullmatch(text[found[left][2] : found[right][1]]):
                found[here] = (replace(found[here][0], kinds=_EITHER), *found[here][1:])
    return [number for number, _, _ in found]


def _words_in(text: str) -> list[tuple[Number, bool]]:
    """Values written as words, and whether the words only point back ('the two models')."""
    text, found = _prepare(text), []
    for match in _WORD_NUMBER.finditer(text):
        before = text[max(0, match.start() - 40) : match.start()]
        if _LABEL_BEFORE.search(before):
            continue
        value = _WORDS[match["first"].lower()] + (_WORDS[match["unit"].lower()] if match["unit"] else 0)
        number = Number(
            _scaled(Decimal(value), match["scale"]),
            _ONLY_PLAIN,
            match[0],
            scaled=bool(match["scale"]),
            unit="times" if match["fold"] else None,
            counts=True,
            noun=_noun(text[match.end() : match.end() + 80]),
        )
        found.append((number, bool(_POINTING_BACK.search(before))))
    return found


@lru_cache(maxsize=256)
def _in_source(text: str) -> tuple[Number, ...]:
    """Everything the text may mean. Reading a source generously avoids rejecting claims that copied it correctly."""
    prepared = _prepare(text)
    numbers = numbers_in(text)
    numbers += [Number(Decimal(d), _ONLY_PLAIN, d, size=Decimal(d)) for d in _FOOTNOTED.findall(prepared)]
    # One large number, or a row of small ones. "227 827 studies" can only be the first.
    spaced = re.findall(r"(?<![\w.,])\d{1,3}(?: \d{3})+(?![\d.])(?! [a-z])", prepared)
    numbers += [Number(Decimal(part), _ONLY_PLAIN, part) for group in spaced for part in group.split()]
    for pair in re.findall(r"(?<![\w.])(\d+)[x×](\d+)(?!\w)", prepared):  # 224x224
        numbers += [Number(Decimal(d), _ONLY_PLAIN, d) for d in pair]
    # A size that is part of a name: LLaVA-7B.
    for digits, scale in re.findall(r"(?<=[A-Za-z][-/])(\d+(?:\.\d+)?)([kKMB])\b", prepared):
        numbers.append(Number(_scaled(Decimal(digits), scale), _ONLY_PLAIN, digits + scale, scaled=True))

    if _PERCENT_HEADER.search(prepared):
        numbers = [n if n.counts or n.unit else replace(n, kinds=_EITHER) for n in numbers]
    # Tables often print 72.7 without a sign, and say nowhere that it is a percentage.
    table = "|" in prepared and any(1 < n.size <= 100 and "." in n.text for n in numbers)
    numbers = [
        replace(n, unsigned=n.size > 1 or (table and n.cell))
        if n.kinds == _ONLY_PLAIN and not (n.counts or n.unit or n.scaled) and abs(n.value) <= 100
        else n
        for n in numbers
    ]
    return (*numbers, *(n for n, _ in _words_in(text)))


def _same_value(claimed: Number, printed: Decimal) -> Match:
    if claimed.value == printed:
        return Match.EXACT
    difference = abs(claimed.value - printed)
    if claimed.step and difference <= claimed.step / 2 and difference <= abs(printed) * _ROUNDING:
        return Match.UNSURE
    return Match.NONE


def _same(claimed: Number, printed: Number) -> Match:
    """0.81 and 81% are the same value. 0.81 and 0.8 are not: rounding is a change the reader should know about."""
    if claimed.unit and printed.unit and claimed.unit != printed.unit:
        return Match.NONE
    fraction, decimals = abs(claimed.value) <= 1, "." in claimed.text and "." in printed.text
    options: list[tuple[Decimal, Match]] = []
    # In "20 to 30%" the 20 is a percentage too, and no number of patients.
    if claimed.kinds & printed.kinds and not (_PERCENT in claimed.kinds and printed.counts and not claimed.counts):
        options.append((printed.value, Match.EXACT))
    if _PERCENT in claimed.kinds and _PLAIN in printed.kinds:
        if abs(printed.value) <= 1:
            options.append((printed.value * 100, Match.EXACT))
        if printed.unsigned:
            options.append((printed.value, Match.UNSURE))
    if _PLAIN in claimed.kinds and _PERCENT in printed.kinds:
        if fraction:
            options.append((printed.value / 100, Match.EXACT))
        elif not claimed.counts and not claimed.unit:
            options.append((printed.value, Match.UNSURE))
    if claimed.kinds == printed.kinds == _ONLY_PLAIN and decimals and not claimed.counts and not claimed.unit:
        if fraction and printed.unsigned:  # a Dice of 0.91 and one of 91.0
            options.append((printed.value / 100, Match.UNSURE))
        elif not fraction and abs(printed.value) <= 1 and not printed.counts and not printed.unit:
            options.append((printed.value * 100, Match.UNSURE))
    return max((min(level, _same_value(claimed, value)) for value, level in options), default=Match.NONE)


def _match(claimed: Number, numbers: Iterable[Number], signs_may_differ: bool) -> Match:
    options = [claimed]
    if signs_may_differ:  # "fell by 0.12" and a printed change of -0.12 say the same
        options.append(replace(claimed, value=-claimed.value))
    return max((_same(option, number) for option in options for number in numbers), default=Match.NONE)


def _uncountable(number: Number, printed: Sequence[Number]) -> bool:
    """A small number word that the source neither has nor contradicts. The writer may have counted a list."""
    if number.scaled or number.value > _COUNTED_BY_THE_WRITER:
        return False
    return not any(n.noun & number.noun and n.value != number.value for n in printed if n.counts)


def _calculated(number: Number, others: Iterable[Number]) -> bool:
    """The difference or the sum of two values that the claim gives as well."""
    values = [o.value for o in others if o is not number]
    return any(
        number.value and abs(number.value) in (abs(a - b), a + b) for n, a in enumerate(values) for b in values[n + 1 :]
    )


def _compare(text: str, sources: Sequence[str], counts: frozenset[int]) -> list[tuple[Number, Match]]:
    """How well each number of the text is printed in the sources. ``counts`` are allowed as words: 'two papers' for two
    cited papers."""
    printed = [n for source in sources for n in _in_source(source)]
    lowers = bool(_DECREASE.search(text))
    names = " ".join(_prepare(s) for s in sources)
    result = []
    for number in numbers_in(text):
        match = _match(number, printed, lowers)
        if match is Match.NONE and number.confidence and not any(n.confidence for n in printed):
            match = Match.UNSURE  # the source gives the bounds, but not their level
        if match is Match.NONE and number.counts and 10 <= number.value < 1000:
            # ChestX-ray14 has 14 findings.
            match = Match(bool(re.search(rf"[A-Za-z]{{3}}-?{re.escape(number.text)}(?!\w)", names)))
        result.append((number, match))
    known = [n for n, match in result if match is not Match.NONE]
    result = [(n, Match.UNSURE if not match and _calculated(n, known) else match) for n, match in result]
    for number, points_back in _words_in(text):
        match = _match(number, printed, False)
        if number.value <= 1 or (points_back and number.value == 2) or int(number.value) in counts:
            match = Match.EXACT
        if match is Match.NONE and _uncountable(number, printed):
            match = Match.UNSURE
        result.append((number, match))
    return result


def missing_numbers(text: str, *sources: str) -> list[str]:
    """Numbers that the sources do not have. What a rule cannot decide is not in the list."""
    return [n.text for n, match in _compare(text, sources, frozenset()) if match is Match.NONE]


def unprinted_numbers(text: str, *sources: str) -> list[str]:
    """Also the numbers that a rule cannot decide, for text that no model judges."""
    return [n.text for n, match in _compare(text, sources, frozenset()) if match is not Match.EXACT]


# --- Readings of a vision model --------------------------------------------------------------------------------------

_VAGUE = frozenset(
    re.findall(
        r"\w+",
        """
    a an the of on in for and or to with by at as is was vs from panel left right top bottom middle model models
    method methods value values bar line point curve class group figure table row column result results
    """,
    )
)
_METRICS = frozenset(
    re.findall(
        r"\w+",
        """
    accuracy acc auroc auc roc auprc f1 macro micro score scores precision recall sensitivity specificity dice
    iou map bleu rouge meteor cider bertscore performance rate mean average median percentage percent
    """,
    )
)


def _stem(word: str) -> str:
    return word[:5] if len(word) > 5 and word.isalpha() else word


def _tokens(text: str) -> set[str]:
    """Words, with 'Model A' and 'Model B' kept apart."""
    words = {_stem(w) for w in re.findall(r"[^\W_]+(?:\.\d+)*", normalise_for_match(text))}
    return {w for w in words if len(w) > 1 or w.isdigit()} | {f"={c}" for c in re.findall(r"\b[A-Z]\b", text)}


_IGNORED, _METRIC_STEMS = {_stem(w) for w in _VAGUE}, {_stem(w) for w in _METRICS}


def _shared(tokens: set[str], known: set[str], squashed: str) -> int:
    return sum(t in known or (len(t) > 3 and t in squashed) for t in tokens)


def _share(tokens: set[str], known: set[str], squashed: str) -> float:
    return _shared(tokens, known, squashed) / len(tokens) if tokens else 1.0


def _product_names(text: str) -> set[str]:
    """CheXagent, LLaVA-Med, GPT-4V: names that say which model or dataset is meant."""
    names = set()
    for word in re.findall(r"[^\W_][\w.]*(?:-[\w.]+)*", unicodedata.normalize("NFKC", text)):
        word = word.rstrip(".")
        parts = word.split("-")
        mixed = any(re.search(r"[a-z].*[A-Z]|[A-Z]{2}.*[a-z]", p) for p in parts)
        numbered = bool(re.search(r"[A-Za-z]{2}", word) and re.search(r"\d", word)) and word[0].isupper()
        if (mixed or numbered) and word.lower() not in _METRICS:
            names.add(word.lower())
    return names


def _named(name: str, text: str) -> bool:
    """The name is in the text, and not only as the start of a longer one: LLaVA is not in 'LLaVA-Med'."""
    pattern = r"[\s-]?".join(re.escape(part) for part in name.split("-"))
    return bool(re.search(rf"(?<![^\W_]){pattern}(?![^\W_]|-[a-z]{{2,}})", text))


class Fit(IntEnum):
    OTHER = 0  # the value was read for something else
    LOOSE = 1  # worded differently, so nothing shows that the claim means this value
    CLEAR = 2


def fit(reading: VisualReading, claim: str, others: Iterable[VisualReading]) -> Fit:
    """Whether the claim is about the thing the value was read for. A value of model A never supports model B."""
    known, lower = _tokens(claim), normalise_for_match(claim)
    squashed = re.sub(r"[\W_]", "", lower)
    products = _product_names(reading.name)
    if products and not any(_named(p, lower) for p in products):
        return Fit.OTHER

    def closeness(name: str) -> tuple[float, int]:
        tokens = _tokens(name) - _IGNORED
        # With an equal share the longer name wins: LLaVA-Med over LLaVA.
        return _share(tokens, known, squashed), _shared(tokens, known, squashed)

    own = closeness(reading.name)
    given = {n.value for n in numbers_in(claim)}
    # Another value whose name fits the claim better is the one the claim should have used, unless it does.
    for other in others:
        used = {n.value for n in numbers_in(other.value)} & given
        if other.value != reading.value and not used and closeness(other.name) > own:
            return Fit.OTHER
    name = _tokens(reading.name) - _IGNORED
    return Fit.CLEAR if _share(name - _METRIC_STEMS, known, squashed) >= 0.5 else Fit.LOOSE


class Origin(StrEnum):
    PRINTED = "printed"
    UNCLEAR = "unclear"  # printed in another form, such as 72.7 for 72.7%
    LABEL = "label"  # part of the name of a value, such as 'class 1'
    READING = "reading"  # only the vision model saw it
    LOOSE_READING = "loose_reading"  # the same, and its name is not the one in the claim
    OTHER_LABEL = "other_label"  # read from the image, but for something else
    CONTRADICTED = "contradicted"
    ABSENT = "absent"


_FROM_AN_IMAGE = frozenset({Origin.READING, Origin.LOOSE_READING})


def _reading_text(reading: VisualReading) -> str:
    header = " (%)" if _PERCENT_HEADER.search(reading.name) else ""
    return f"{reading.value} {reading.unit or ''}{header}"


def _is_label(number: Number, text: str, names: Iterable[str]) -> bool:
    """'class 1' in the claim and in the name of a value."""
    pattern = re.compile(rf"([^\W\d_]+)[\s-]{re.escape(number.text)}(?![\w%]|\.\d)", re.IGNORECASE)
    in_claim = {m.lower() for m in pattern.findall(_prepare(text))}
    return any(m.lower() in in_claim for name in names for m in pattern.findall(_prepare(name)))


def origins(text: str, records: Sequence[EvidenceRecord]) -> dict[str, Origin]:
    """Where each number of a claim comes from."""
    readings = [(r, i.readings) for i in (e.interpretation for e in records) if i for r in i.readings]
    fits = {id(r): fit(r, text, others) for r, others in readings}
    printed = [r.quote for r in records]
    printed += [_reading_text(r) for r, _ in readings if r.check is ReadingCheck.MATCHED and fits[id(r)] is Fit.CLEAR]
    counts = frozenset({len({r.paper_id for r in records}), len(records)}) - {0}
    lowers = bool(_DECREASE.search(text))
    names = [r.name for r, _ in readings if fits[id(r)] is not Fit.OTHER]
    described = [i.description for i in (r.interpretation for r in records) if i] + [r.name for r, _ in readings]
    found: dict[str, Origin] = {}
    values: list[Number] = []
    compared = _compare(text, printed, counts)
    for number, match in compared:
        same = [r for r, _ in readings if _match(number, _in_source(_reading_text(r)), lowers)]
        best = max((fits[id(r)] for r in same), default=None)
        if match is Match.EXACT:
            origin = Origin.PRINTED
        elif _is_label(number, text, names):
            origin = Origin.LABEL
        elif any(r.check is ReadingCheck.MISMATCHED for r in same):
            origin = Origin.CONTRADICTED
        elif best is Fit.CLEAR:
            origin = Origin.READING
        elif best is Fit.LOOSE:
            origin = Origin.LOOSE_READING
        elif match is Match.UNSURE:
            origin = Origin.UNCLEAR
        elif same:
            origin = Origin.OTHER_LABEL
        elif any(_match(number, _in_source(d), lowers) for d in described):
            origin = Origin.READING
        else:
            origin = Origin.ABSENT
        found[number.text] = origin
        if origin not in (Origin.ABSENT, Origin.OTHER_LABEL, Origin.CONTRADICTED, Origin.LABEL):
            values.append(number)
    for number, _ in compared:
        if found[number.text] is Origin.ABSENT and _calculated(number, values):
            found[number.text] = Origin.UNCLEAR
    return found


def rests_on_a_reading(claim: Claim, records: Sequence[EvidenceRecord]) -> bool:
    """The claim has something in it that only the vision model saw, so the reader has to be told."""
    if not any(r.interpretation for r in records):
        return False
    found = {o for o in origins(claim.text, records).values() if o is not Origin.LABEL}
    if found:
        return bool(found & _FROM_AN_IMAGE)
    # No number to follow. The claim is confirmed when print says it, or when all that was read is also printed.
    known = _tokens(" ".join(r.quote for r in records if r.interpretation is None))
    if known and _tokens(claim.text) - _IGNORED <= known:
        return False
    readings = [r for e in records if e.interpretation for r in e.interpretation.readings]
    text = normalise_for_match(claim.text)
    matched = [r for r in readings if r.check is ReadingCheck.MATCHED]
    if any(normalise_for_match(r.value) in text for r in matched):
        return False
    return not readings or len(matched) < len(readings)


# --- The checks ------------------------------------------------------------------------------------------------------


def check_citation(records: list[EvidenceRecord], cited: int) -> CheckResult:
    ok = cited > 0 and len(records) == cited
    detail = None if ok else ("The claim cites nothing." if cited == 0 else "A cited source is not in the evidence.")
    return CheckResult(check=VerificationCheck.CITATION_EXISTS, passed=ok, detail=detail)


def check_numbers(text: str, records: list[EvidenceRecord]) -> CheckResult:
    """Every number in the claim has to be in the evidence it cites.

    Values that a vision model read from an image count unless they were read for something else or the printed text
    contradicts them. The result then says that nothing printed confirms them. When a rule cannot tell whether a value
    is printed, the check passes with a note, and the model that judges the claim gets the note.
    """
    found = origins(text, records)

    def those(origin: Origin) -> str:
        return ", ".join(n for n, o in found.items() if o is origin)

    problems = [
        (Origin.CONTRADICTED, "The printed text gives another value than the image reading: {}."),
        (Origin.OTHER_LABEL, "Read from the image for something else than the claim says: {}."),
        (Origin.ABSENT, "Not in the cited evidence: {}."),
    ]
    wrong = [message.format(those(origin)) for origin, message in problems if those(origin)]
    detail = " ".join(wrong) or None
    if not wrong:
        notes = [
            (Origin.READING, "Read from the image, not confirmed by printed text: {}."),
            (Origin.LOOSE_READING, "Read from the image under a name that the claim does not use: {}."),
            (Origin.UNCLEAR, "Not printed in this form: {}."),
        ]
        detail = " ".join(message.format(those(origin)) for origin, message in notes if those(origin)) or None
    return CheckResult(check=VerificationCheck.NUMBERS_IN_EVIDENCE, passed=not wrong, detail=detail)
