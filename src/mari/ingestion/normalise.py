"""Turn MinerU's blocks into ``DocumentElement`` objects.

Most of the work is pairing captions with figures and tables. The parser often leaves a caption as ordinary text, or
returns each panel of a figure as a separate image, and both would break "Figure 2" as a citation target.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ..contracts.base import BBox, ElementId, PaperId
from ..contracts.documents import DocumentElement, ElementKind, PageRegion, TableData
from ..contracts.labels import caption_label
from ..graph.reference_lists import entry_ranges, is_entry, is_rest_of_entry
from .pdf import PdfFile
from .regions import Box, grow, ink_share, ruled_area
from .regions import area as _area
from .regions import shared as _shared
from .regions import union as _union
from .tables import parse_html_table, table_to_text

_FURNITURE = {"header", "footer", "page_number", "aside_text"}
_SIMPLE = {
    "doc_title": ElementKind.TITLE,
    "paragraph_title": ElementKind.HEADING,
    "text": ElementKind.PARAGRAPH,
    "ref_text": ElementKind.REFERENCE,
    "equation": ElementKind.EQUATION,
    "code": ElementKind.CODE,
    "page_footnote": ElementKind.FOOTNOTE,
    "index": ElementKind.LIST,
}
_REFERENCES = re.compile(r"^\W*(?:\d+\W+)?(references?|bibliography|literature cited|works cited)\W*$", re.IGNORECASE)
_REFERENCE_ITEM = re.compile(r"^\s*(?:\[?\d{1,3}[\].]|\d{1,3}\s+[A-Z]|[A-Z][\w'’-]+,?\s+[A-Z]{1,3}[.,\s])")
#: A line of an entry that the parser took for a heading, such as "Med. Imaging (2024)."
_REFERENCE_LINE = re.compile(
    r"\((?:[^()]*\W)?(?:19|20)\d\d\)\W*$|\b(?:19|20)\d\d;\s*\d|\bet al\b|^[a-z].{0,150}\.$|\bIEEE\b|Springer"
)
_BACK_MATTER = re.compile(
    r"^\W*((disclaimer/)?publisher.?s note|acknowledge?ments?|author|competing interests|data availability|"
    r"additional information|supplementary|open access|appendix|funding|ethics)",
    re.IGNORECASE,
)

_SECTION_NAME = re.compile(
    r"^\W*(?:\d+\W+)?(abstract|introduction|background|(materials? and )?methods?|results?|discussion|"
    r"conclusions?)\W*$",
    re.IGNORECASE,
)

_ON_NEXT_PAGE = re.compile(r"see (the )?next page", re.IGNORECASE)

_LOGO_AREA = 0.02  # smaller unlabelled images are logos, icons and badges
_BLANK = 0.005  # share of printed pixels below which an area is empty paper
_LONGEST_HEADING = 180  # characters; longer "headings" are paragraphs in a bold or unusual font
_MAX_CAPTION_DISTANCE = 0.35  # in page heights

_EQUATION_NUMBER = re.compile(r"\((?:Equation|Eq\.)\s*\d+\)$")


@dataclass(eq=False)
class _Block:
    page: int
    index: int
    type: str
    box: Box
    text: str = ""
    level: int = 1
    continues: bool = False
    caption: str = ""
    caption_box: Box | None = None
    caption_page: int | None = None  # set when the caption is on another page
    footnote: str = ""
    label: str | None = None
    kind: ElementKind = ElementKind.PARAGRAPH
    table: TableData | None = None
    is_sentence: bool = False  # running text that only looks like a caption
    in_drawing: bool = False  # set in another font than the running text, like the words in a figure
    parts: list[_Block] = field(default_factory=list)
    other_captions: list[tuple[str, Box]] = field(default_factory=list)  # of neighbours, given to this one by mistake


def inline_text(content: Any) -> str:
    """Plain text of MinerU's inline spans. Formulas become LaTeX between dollar signs."""
    if isinstance(content, str):
        return content
    pieces = []
    for span in content or []:
        if span.get("type") == "equation_inline":
            pieces.append(f"${span['content']}$")
        elif "content" in span:
            pieces.append(inline_text(span["content"]))
    return "".join(pieces)


def _clean(text: str) -> str:
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


def _x_overlap(a: Box, b: Box) -> float:
    """Overlap as a share of the narrower box."""
    width = min(a[2] - a[0], b[2] - b[0])
    return max(min(a[2], b[2]) - max(a[0], b[0]), 0) / width if width > 0 else 0


def _bbox(box: Box) -> BBox:
    x0, y0, x1, y1 = (min(max(value, 0.0), 1.0) for value in box)
    return BBox(x0=x0, y0=y0, x1=max(x0, x1), y1=max(y0, y1))


def _read_block(page: int, index: int, raw: dict[str, Any]) -> _Block:
    kind = raw["type"]
    block = _Block(page, index, kind, tuple(raw["bbox"]), level=raw.get("level") or 1)
    block.continues = bool(raw.get("continues_prev"))
    if kind in ("image", "chart", "table", "code"):
        captions = []
        for child in raw["content"]:
            text = _clean(inline_text(child.get("content")))
            if child["type"].endswith("_caption"):
                captions.append((text, tuple(child["bbox"])))
            elif child["type"].endswith("_footnote"):
                block.footnote = f"{block.footnote} {text}".strip()
            elif child["type"].endswith("_body"):
                block.box = tuple(child["bbox"])
                block.text = (child.get("content") or "").strip()
        captions, block.other_captions = _own_captions(captions, kind)
        block.caption = " ".join(text for text, _ in captions)
        block.caption_box = _union([box for _, box in captions]) if captions else None
        block.label = caption_label(block.caption)
        if kind != "code":
            block.kind = ElementKind.TABLE if kind == "table" else ElementKind.FIGURE
        else:
            block.kind = ElementKind.CODE
        if kind in ("image", "table") and block.label:  # the printed label knows better than the layout model
            block.kind = _label_kind(block.label)
        if kind == "table":
            block.table = parse_html_table(block.text)
            if block.table:
                block.text = table_to_text(block.table)
            elif not block.caption:
                _take_caption_from_table(block)
        elif kind != "code":
            block.text = ""  # descriptions written by MinerU's model are not text printed in the paper
    elif kind == "list":
        items = [_clean(inline_text(child.get("content"))) for child in raw["content"]]
        block.text = "\n".join(item for item in items if item)
        block.kind = ElementKind.REFERENCE if raw.get("sub_type") == "ref_text" else ElementKind.LIST
    else:
        block.text = _clean(inline_text(raw.get("content")))
        block.kind = ElementKind.FURNITURE if kind in _FURNITURE else _SIMPLE.get(kind, ElementKind.PARAGRAPH)
        if block.kind is ElementKind.HEADING and len(block.text) > _LONGEST_HEADING:
            block.kind = ElementKind.PARAGRAPH
    return block


def _own_captions(captions: list[tuple[str, Box]], kind: str) -> tuple[list[tuple[str, Box]], list[tuple[str, Box]]]:
    """Split off the captions of neighbouring figures and tables. Returns (own, others)."""
    starts = [n for n, (text, _) in enumerate(captions) if caption_label(text)]
    if len({caption_label(captions[n][0]) for n in starts}) < 2:
        return captions, []
    wanted = ElementKind.TABLE if kind == "table" else ElementKind.FIGURE
    own = next((n for n in starts if _label_kind(caption_label(captions[n][0]) or "") is wanted), starts[0])
    end = next((n for n in starts if n > own), len(captions))
    others = []
    for n in starts:
        if n != own:
            stop = next((m for m in starts if m > n), len(captions))
            pieces = captions[n:stop]
            others.append((" ".join(text for text, _ in pieces), _union([box for _, box in pieces])))
    return captions[own:end], others


def _take_caption_from_table(block: _Block) -> None:
    """The caption is sometimes read as the first row."""
    first, _, rest = block.text.partition("\n")
    title = " ".join(first.split())
    if label := caption_label(title):
        block.caption, block.caption_box, block.label, block.text = title, block.box, label, rest


def _is_visual(block: _Block) -> bool:
    return block.kind in (ElementKind.FIGURE, ElementKind.TABLE)


def _loose_label(block: _Block) -> str | None:
    """The label of a caption that the parser returned as ordinary text."""
    return None if block.is_sentence else caption_label(block.text)


def _label_kind(label: str) -> ElementKind:
    return ElementKind.TABLE if "Table" in label else ElementKind.FIGURE


@dataclass(frozen=True)
class _Style:
    """Where a paper prints its captions. Most print them above tables and below figures, but not all."""

    above: dict[ElementKind, bool]
    wrong_side: dict[ElementKind, float]  # added to the distance of a caption on the other side

    @classmethod
    def of(cls, pages: dict[int, list[_Block]], pdf: PdfFile) -> _Style:
        """Count the captions that have a visual, or the outer line of a table, on one side only."""
        above, wrong_side = {}, {}
        votes = {ElementKind.TABLE: [0, 0], ElementKind.FIGURE: [0, 0]}
        for page, blocks in pages.items():
            captions = [(b.label, b.caption_box) for b in blocks if _is_visual(b) and b.label and b.caption_box]
            captions += [(_loose_label(b), b.box) for b in blocks if not _is_visual(b)]
            known = {label for label, _ in captions}
            captions += [(k, region.as_tuple()) for k, (region, _) in pdf.captions(page).items() if k not in known]
            for label, box in captions:
                if not label or not re.search("Figure|Table", label):
                    continue
                kind = _label_kind(label)
                pieces = [v.box for v in blocks if _is_visual(v) and _area(v.box) < 0.8]
                if kind is ElementKind.TABLE:
                    pieces += [b.box for b in blocks if _is_fragment(b, blocks) and not _loose_label(b)]
                sides = _sides(box, pieces)
                if kind is ElementKind.TABLE and not any(sides):
                    sides = _sides(box, [(x0, y, x1, y) for x0, x1, y in pdf.rules(page) if 0.06 < y < 0.94])
                if sides[0] != sides[1]:
                    votes[kind][sides[1]] += 1
        for kind, counts in votes.items():
            above[kind] = counts[1] > counts[0] if counts[0] != counts[1] else kind is ElementKind.TABLE
            is_clear = max(counts) >= 2 and max(counts) >= 0.75 * sum(counts)
            wrong_side[kind] = 0.15 if is_clear else 0.05
        return cls(above, wrong_side)


def _sides(caption: Box, pieces: list[Box]) -> tuple[bool, bool]:
    """Whether one of ``pieces`` is right above the caption, and whether one is right below it."""
    near = [p for p in pieces if min(p[2], caption[2]) - max(p[0], caption[0]) > 0.3 * (p[2] - p[0])]
    return (
        any(-0.01 <= caption[1] - p[3] <= 0.04 for p in near),
        any(-0.01 <= p[1] - caption[3] <= 0.04 for p in near),
    )


_USUAL = _Style(
    {ElementKind.TABLE: True, ElementKind.FIGURE: False}, {ElementKind.TABLE: 0.05, ElementKind.FIGURE: 0.05}
)


def _distance(visual: Box, caption: Box, kind: ElementKind, style: _Style = _USUAL) -> float:
    """How far a caption is from a visual, with an addition when it is on the side where the paper prints none."""
    wrong_above = 0 if style.above.get(kind, False) else style.wrong_side.get(kind, 0.05)
    wrong_below = style.wrong_side.get(kind, 0.05) if style.above.get(kind, False) else 0
    below = caption[1] - visual[3]
    above = visual[1] - caption[3]
    if below >= -0.02:
        gap = max(below, 0) + wrong_below
    elif above >= -0.02:
        gap = max(above, 0) + wrong_above
    else:  # side by side
        gap = max(caption[0] - visual[2], visual[0] - caption[2], 0) + 0.02
        return gap
    return gap + (0.25 if _x_overlap(visual, caption) < 0.1 else 0)


def _is_body_text(block: _Block) -> bool:
    """Running text, as opposed to a table cell or a word inside a drawing."""
    return (
        not _is_visual(block)
        and not block.in_drawing
        and block.kind is not ElementKind.FURNITURE
        and len(block.text) > 100
        and block.box[2] - block.box[0] > 0.2
    )


def _is_fragment(block: _Block, page: list[_Block]) -> bool:
    """A cell or drawing label that the parser returned as its own block."""
    if _is_visual(block) or len(block.text) > 80 or block.kind in (ElementKind.TITLE, ElementKind.REFERENCE):
        return False
    if block.kind is ElementKind.FURNITURE:
        return block.type == "header" and block.box[1] > 0.05
    if block.kind is ElementKind.HEADING:  # a real heading stands alone on its line; a column title does not
        middle = (block.box[1] + block.box[3]) / 2
        return any(other is not block and other.box[1] <= middle <= other.box[3] for other in page)
    return True


def _inside(inner: Box, outer: Box) -> bool:
    return _shared(inner, outer) >= 0.8 * _area(inner) > 0


def _hide_backgrounds(blocks: list[_Block], pdf: PdfFile) -> None:
    """Logos and page backgrounds are not figures. A small image that holds text or touches a caption is no logo."""
    captions = [b.box for b in blocks if not _is_visual(b) and _loose_label(b)]
    body = [b for b in blocks if _is_body_text(b)]
    small = [b for b in blocks if b.kind is ElementKind.FIGURE and _area(b.box) < _LOGO_AREA and 0.12 < b.box[1] < 0.9]
    has_figure = any(_label_kind(_loose_label(b) or "") is ElementKind.FIGURE for b in blocks if _loose_label(b))
    is_drawn_in_pieces = has_figure and len(small) >= 3
    for block in blocks:
        if block.kind is ElementKind.FIGURE and not block.label:
            behind_text = sum(_inside(text.box, block.box) for text in body) >= 2
            is_logo = (
                _area(block.box) < _LOGO_AREA
                and not block.caption
                and len(pdf.text_in(block.page, _bbox(block.box), margin=0).split()) < 6
                and not any(_distance(block.box, box, ElementKind.FIGURE) < 0.03 for box in captions)
            )
            if behind_text or (is_logo and not (is_drawn_in_pieces and block in small)):
                block.kind = ElementKind.FURNITURE


def _grow_caption(owner: _Block, blocks: list[_Block], pdf: PdfFile) -> None:
    """Add the rest of a caption that continues under its bold title or in a second column."""
    assert owner.caption_box is not None
    first = owner.caption_box
    free = [b for b in blocks if b.kind in (ElementKind.PARAGRAPH, ElementKind.HEADING, ElementKind.FOOTNOTE)]
    only_label = owner.label is not None and len(_squash(owner.caption)) <= len(_squash(owner.label)) + 1
    unfinished = owner.caption[-1:] not in ".?!" or (bool(owner.parts) and owner.parts[0].kind is ElementKind.HEADING)

    body_font = pdf.body_fonts[0] if pdf.body_fonts else None
    if not only_label and pdf.main_font(owner.page, _bbox(first)) != body_font:
        # A caption set differently from the running text does not go on in the font of the running text.
        # Some journals do print the explanation of a figure like that, below a bold title.
        free = [
            b
            for b in free
            if pdf.main_font(b.page, _bbox(b.box)) != body_font
            or (owner.kind is ElementKind.FIGURE and not b.text[:1].islower())
        ]

    def continues(block: _Block) -> bool:
        gap = block.box[1] - first[3]
        if block in owner.parts or _loose_label(block) is not None:
            return False
        if only_label:  # some journals print "Fig. 1." on a line of its own
            return -0.012 <= gap <= 0.03 and _x_overlap(block.box, first) > 0.3
        return unfinished and -0.012 <= gap <= 0.006 and abs(block.box[0] - first[0]) < 0.02

    below = next((b for b in free if continues(b)), None)
    if below:
        owner.parts.append(below)
        owner.caption = f"{owner.caption} {below.text}"
        owner.caption_box = first = _union([first, below.box])
    beside = next(
        (
            b
            for b in free
            if b not in owner.parts
            and 0 < b.box[0] - first[2] < 0.06
            and abs(b.box[1] - first[1]) < 0.012
            and -0.04 <= first[3] - b.box[3] <= 0.06
            and len(b.text) > 40
            and _loose_label(b) is None
        ),
        None,
    )
    if beside:
        owner.parts.append(beside)
        owner.caption = f"{owner.caption} {beside.text}"
        owner.caption_box = _union([first, beside.box])


def _cut_rows_from_caption(owner: _Block, pdf: PdfFile) -> None:
    """Shorten a caption into which the parser also read the first rows of its table."""
    region, text = pdf.captions(owner.page).get(owner.label or "", (None, ""))
    if region is None or owner.caption_box is None or not _squash(owner.caption).startswith(_squash(text)):
        return
    x0, _, x1, y1 = owner.caption_box
    if y1 - region.y1 < 0.01:
        return
    lines = pdf.layout_text(owner.page, _bbox((x0, region.y1, x1, y1))).splitlines()
    if sum(" | " in line for line in lines) >= 0.4 * len(lines) > 0:
        owner.caption, owner.caption_box = text, region.as_tuple()


def _squash(text: str) -> str:
    return re.sub(r"\W+", "", text).casefold()


def _cut_at(text: str, squashed_length: int) -> str:
    """The start of ``text`` that holds ``squashed_length`` letters and digits."""
    count = 0
    for number, character in enumerate(text):
        if count == squashed_length:
            return text[:number].strip()
        count += len(_squash(character))
    return text


def _collect_fragments(owner: _Block, blocks: list[_Block], below: bool, claimed: list[Box]) -> Box | None:
    """The area of a table that was returned as loose cells, on one side of its caption."""
    caption = owner.caption_box
    assert caption is not None
    cells = [b for b in blocks if b not in owner.parts and _is_fragment(b, blocks)]
    cells = [b for b in cells if not any(_inside(b.box, box) for box in claimed)]
    found: list[_Block] = []
    edge = caption[3] if below else caption[1]
    for cell in sorted(cells, key=lambda b: b.box[1] if below else -b.box[3]):
        gap = cell.box[1] - edge if below else edge - cell.box[3]
        if gap < -0.02 and not found:
            continue
        if gap > 0.045:
            break
        found.append(cell)
        edge = max(edge, cell.box[3]) if below else min(edge, cell.box[1])
    area = _union([c.box for c in found]) if found else caption
    if any(_is_body_text(b) and _shared(b.box, area) > 0.3 * _area(b.box) for b in blocks):
        # The cells of this column only: headings of the column beside it are not part of the table.
        found = [b for b in found if caption[0] - 0.02 <= (b.box[0] + b.box[2]) / 2 <= caption[2] + 0.02]
    return _union([b.box for b in found]) if len(found) >= 4 else None


def _undo_false_tables(blocks: list[_Block], pdf: PdfFile) -> list[_Block]:
    """Replace ordinary text that was taken for a table with PyMuPDF's paragraphs.

    It happens on title pages and other pages in two columns, and would mix the lines of the columns.
    """
    output: list[_Block] = []
    for block in blocks:
        printed = pdf.text_blocks(block.page, _bbox(block.box)) if block.type == "table" else []
        if not printed or block.table or block.label or not _is_prose(block, printed, blocks):
            output.append(block)
            continue
        output += [_printed_block(block.page, region, lines) for region, lines in printed]
    for number, block in enumerate(output):
        block.index = number
    return output


def _printed_block(page: int, region: BBox, lines: list[str]) -> _Block:
    text = _clean(re.sub(r"(?<=[a-z])- (?=[a-z])", "", " ".join(lines)))
    is_heading = any(pattern.match(text) for pattern in (_REFERENCES, _SECTION_NAME))
    return _Block(
        page,
        0,
        "text",
        region.as_tuple(),
        text,
        kind=ElementKind.HEADING if is_heading else ElementKind.PARAGRAPH,
    )


def _is_prose(block: _Block, printed: list[tuple[BBox, list[str]]], blocks: list[_Block]) -> bool:
    for other in blocks:  # a real table stands next to its caption
        if "Table" in (_loose_label(other) or "") and _distance(block.box, other.box, ElementKind.TABLE) < 0.05:
            return False
    if block.page == 1:
        return True
    sizes = [(sum(len(line.split()) for line in lines), len(lines)) for _, lines in printed]
    prose = sum(words for words, lines in sizes if words >= 30 and words / lines >= 6)
    return prose >= 0.4 * sum(words for words, _ in sizes)


def _absorb_panels(owner: _Block, blocks: list[_Block], owners: list[_Block], consumed: set[int]) -> None:
    """Add unlabelled visuals that overlap a figure or touch it: panels that were too far from the caption."""
    if owner.kind is not ElementKind.FIGURE:
        return
    barriers = [o.caption_box for o in owners if o.caption_box] + [o.box for o in owners if o is not owner]
    barriers += [b.box for b in blocks if _is_body_text(b) and id(b) not in consumed]
    free = [b for b in blocks if _is_visual(b) and not b.label and id(b) not in consumed]
    changed = True
    while changed:
        changed = False
        for panel in free:
            x0, y0, x1, y1 = owner.box
            near = (x0 - 0.03, y0 - 0.03, x1 + 0.03, y1 + 0.03)
            joined = _union([owner.box, panel.box])
            blocked = any(
                _shared(barrier, joined) > max(_shared(barrier, owner.box), 0.3 * _area(barrier))
                for barrier in barriers
            )
            if blocked or _shared(near, panel.box) <= 0:
                continue
            owner.box = joined
            consumed.add(id(panel))
            free.remove(panel)
            changed = True
            break


def _take_whole_figure(owner: _Block, blocks: list[_Block], consumed: set[int], style: _Style, pdf: PdfFile) -> None:
    """On a page with one caption, all drawings belong to it, also those far from the part that was found."""
    text = [b.box for b in blocks if _is_body_text(b) and not b.in_drawing and id(b) not in consumed]

    def is_free(box: Box) -> bool:
        return not any(_shared(b, box) > 0.3 * _area(b) for b in text)

    panels = [b for b in blocks if _is_visual(b) and not b.label and id(b) not in consumed and _area(b.box) < 0.8]
    if panels:
        drawn = _union([p.box for p in panels])
        # Without a drawing next to the caption, its place was a guess, and may be the head of the page.
        is_guess = owner.type == "caption" and not any(_shared(p.box, owner.box) for p in panels)
        whole = drawn if is_guess and _area(owner.box) < 0.1 else _union([owner.box, drawn])
        if is_free(whole):
            owner.box = whole
            consumed |= {id(p) for p in panels}
    caption = owner.caption_box
    if caption and (before := _space_before(caption, text + _equation_rows(blocks))) and owner.box[2] <= caption[0]:
        whole = _union([owner.box, before])
        if _shared(owner.box, before) and owner.box[1] > caption[1] - 0.02 and is_free(whole):
            owner.box = whole
    if caption is None or style.above[owner.kind] or caption[2] - caption[0] < 0.6:
        return
    top = max((box[3] for box in text if box[3] <= caption[1] + 0.01), default=0.05)
    space = (min(caption[0], owner.box[0]), top + 0.004, max(caption[2], owner.box[2]), caption[1] - 0.004)
    if _area(owner.box) < 0.4 * _area(space) and is_free(space) and pdf.has_graphics(owner.page, _bbox(space)):
        owner.box = space


def _detach_misplaced_captions(blocks: list[_Block], style: _Style, pdf: PdfFile) -> None:
    """Undo the parser's pairing where it cannot be right.

    That is when the caption is on the side where the paper prints none and another caption waits for a visual, or
    when a narrow caption stands beside a drawing that the parser did not give it.
    """
    loose = [(_loose_label(b), b.box) for b in blocks if not _is_visual(b) and _loose_label(b)]
    spaces = [space for label, box in loose if (space := _drawing_beside(label, box, blocks, pdf))]
    for block in list(blocks):
        if not (_is_visual(block) and block.label and block.caption_box):
            continue
        is_above = block.caption_box[3] <= block.box[1] + 0.02
        is_below = block.caption_box[1] >= block.box[3] - 0.02
        on_wrong_side = is_above != is_below and is_above != style.above[block.kind]
        beside_others = any(_inside(block.box, space) for space in spaces)
        is_misplaced = on_wrong_side and bool(loose) and (style.wrong_side[block.kind] > 0.1 or beside_others)
        if block.kind is ElementKind.FIGURE and (is_above or is_below):
            is_misplaced = is_misplaced or _drawing_beside(block.label, block.caption_box, blocks, pdf) is not None
        if is_misplaced:
            blocks.append(_Block(block.page, block.index, "text", block.caption_box, block.caption))
            block.label, block.caption, block.caption_box = None, "", None


def _drawing_beside(label: str | None, caption: Box, blocks: list[_Block], pdf: PdfFile) -> Box | None:
    """The drawing to the right of a narrow caption of several lines."""
    printed = pdf.captions(blocks[0].page).get(label or "")
    if printed:  # the parser may have cut the caption after its title
        caption = _union([caption, printed[0].as_tuple()])
    solid = [b.box for b in blocks if _is_body_text(b)]
    solid += [b.caption_box if _is_visual(b) else b.box for b in blocks if (b.label or _loose_label(b))]
    solid += [b.box for b in blocks if b.kind is ElementKind.TABLE]
    space = _space_beside(caption, [box for box in solid if box and not _inside(box, caption)])
    page = blocks[0].page
    if space and ink_share(pdf, page, space) > 0.02 and pdf.has_graphics(page, _bbox(space)):
        return space
    return None


def _pair_captions(blocks: list[_Block], pdf: PdfFile, unpaired: list[_Block], style: _Style) -> list[_Block]:
    """Give each caption on one page its visual, joining the panels of one figure.

    Captions without a visual are added to ``unpaired``.
    """
    page = blocks[0].page
    _hide_backgrounds(blocks, pdf)

    _detach_misplaced_captions(blocks, style, pdf)

    # Every caption: those the parser attached, and those it left as text.
    owners = [b for b in blocks if _is_visual(b) and b.label]
    taken = {b.label for b in owners}
    for block in blocks:
        if block.kind not in (ElementKind.PARAGRAPH, ElementKind.HEADING, ElementKind.FOOTNOTE):
            continue
        label = _loose_label(block)
        if label is None or label in taken or not re.search("Figure|Table|Scheme|Chart", label):
            continue
        taken.add(label)
        owner = _Block(page, block.index, "caption", block.box, kind=_label_kind(label), label=label)
        owner.caption, owner.caption_box, owner.parts = block.text, block.box, [block]
        owners.append(owner)
    for owner in owners:
        _cut_rows_from_caption(owner, pdf)
        _grow_caption(owner, blocks, pdf)
    for label, (region, text) in pdf.captions(page).items():
        if label in taken or not re.search("Figure|Table|Scheme|Chart", label):
            continue
        for owner in owners:  # MinerU may have joined two captions
            position = _squash(owner.caption).find(_squash(text)[:40])
            if position > 0:
                owner.caption = _cut_at(owner.caption, position)
                printed = pdf.captions(page).get(owner.label or "")
                owner.caption_box = printed[0].as_tuple() if printed else owner.caption_box
        taken.add(label)
        owner = _Block(page, len(blocks), "caption", region.as_tuple(), kind=_label_kind(label), label=label)
        owner.caption, owner.caption_box = text, region.as_tuple()
        owner.parts = [b for b in blocks if not _is_visual(b) and _squash(b.text) and _squash(b.text) in _squash(text)]
        _grow_caption(owner, blocks, pdf)
        owners.append(owner)

    beside = {
        number: space
        for number, owner in enumerate(owners)
        if owner.type == "caption"
        and owner.kind is ElementKind.FIGURE
        and owner.caption_box
        and (space := _drawing_beside(owner.label, owner.caption_box, blocks, pdf))
    }
    body = [b for b in blocks if _is_body_text(b) and not _loose_label(b) and not any(b in o.parts for o in owners)]
    joined: dict[int, list[_Block]] = {number: [] for number in beside}
    for visual in blocks:
        if not _is_visual(visual) or visual.label:
            continue
        holder = next((n for n, space in beside.items() if _shared(visual.box, space) > 0.5 * _area(visual.box)), None)
        if holder is not None:
            joined[holder].append(visual)
            continue
        options = []
        for number, owner in enumerate(owners):
            if number in beside:
                continue
            # A table may be printed as an image, but a figure caption never belongs to parsed table text.
            if visual.kind is ElementKind.TABLE and owner.kind is ElementKind.FIGURE:
                continue
            if owner.type != "caption" and owner.kind is not visual.kind:
                continue
            assert owner.caption_box is not None
            gap = _distance(visual.box, owner.caption_box, owner.kind, style)
            low, high = sorted(((owner.caption_box[1] + owner.caption_box[3]) / 2, (visual.box[1] + visual.box[3]) / 2))
            if any(low < (b.box[1] + b.box[3]) / 2 < high and _x_overlap(b.box, visual.box) > 0.8 for b in body):
                gap += 0.3  # running text stands between them
            options.append((gap + (0 if owner.type == "caption" else 0.03), number))
        if options and min(options)[0] <= _MAX_CAPTION_DISTANCE:
            joined.setdefault(min(options)[1], []).append(visual)

    consumed: set[int] = set()
    kept = []
    alone = []
    # Those with a visual come first, then tables, so that a search for empty space finds only what is left over.
    order = sorted(range(len(owners)), key=lambda n: (n not in joined, owners[n].kind is ElementKind.FIGURE))
    for number in order:
        owner = owners[number]
        panels = joined.get(number, [])
        if number in beside:
            owner.box = beside[number]
        elif owner.type == "caption" and not panels:
            claimed = [o.caption_box for o in owners if o is not owner and o.caption_box] + [o.box for o in kept]
            is_table, is_above = owner.kind is ElementKind.TABLE, style.above[owner.kind]
            area = _collect_fragments(owner, blocks, is_above, claimed) if is_table else None
            area = area or _empty_space(owner, blocks, style, claimed, pdf)
            area = area or (_collect_fragments(owner, blocks, not is_above, claimed) if is_table else None)
            if area is None:
                alone.append(owner)
                continue
            owner.box = area
        elif owner.type == "caption":
            owner.box = _union([p.box for p in panels])
            owner.index = min(p.index for p in panels)
        elif panels:
            owner.box = _union([owner.box, *(p.box for p in panels)])
        for panel in panels:
            if panel.kind is ElementKind.TABLE:
                owner.text = "\n".join(filter(None, (owner.text, panel.text)))
                owner.table = panel.table if owner.table is None and len(panels) == 1 else owner.table
            owner.footnote = f"{owner.footnote} {panel.footnote}".strip()
        consumed |= {id(part) for part in (*panels, *owner.parts)}
        kept.append(owner)

    for missed in list(alone):
        if other := _taken_by_neighbour(missed, kept, blocks, consumed):
            owner, visual = other
            missed.box, missed.text, missed.table = owner.box, "", None
            owner.box, owner.text, owner.table = visual.box, visual.text, visual.table
            alone.remove(missed)
            kept.append(missed)
            consumed |= {id(part) for part in (visual, *missed.parts)}

    for owner in list(kept):
        for found in _split_at_captions(owner, [*kept, *alone], alone, style, pdf):
            if found in alone:
                alone.remove(found)
                kept.append(found)
                consumed |= {id(part) for part in found.parts}
    for owner in kept:
        _absorb_panels(owner, blocks, [*kept, *alone], consumed)
    if len(kept) == 1 and not alone and kept[0].kind is ElementKind.FIGURE:
        _take_whole_figure(kept[0], blocks, consumed, style, pdf)
    unpaired += alone

    owned = {id(owner) for owner in kept}
    rest = [b for b in blocks if id(b) not in consumed and id(b) not in owned]
    visuals = kept + [b for b in rest if _is_visual(b)]
    # Words inside a drawing or a table are part of it, not of the running text.
    rest = [b for b in rest if not (_is_fragment(b, blocks) and any(_inside(b.box, v.box) for v in visuals))]
    return sorted(kept + rest, key=lambda b: b.index)


def _taken_by_neighbour(
    missed: _Block, owners: list[_Block], blocks: list[_Block], consumed: set[int]
) -> tuple[_Block, _Block] | None:
    """Find a visual that the parser gave to the caption above it, although it belongs to ``missed`` below it.

    The sign is a second, unlabelled visual right above that other caption. Returns the wrong owner and that visual.
    """
    assert missed.caption_box is not None
    for owner in owners:
        caption = owner.caption_box
        if caption is None or not (
            caption[3] - 0.01 <= owner.box[1]
            and -0.01 <= missed.caption_box[1] - owner.box[3] <= 0.05
            and _x_overlap(owner.box, missed.caption_box) > 0.3
        ):
            continue
        for visual in blocks:
            is_free = _is_visual(visual) and not visual.label and id(visual) not in consumed
            if is_free and -0.01 <= caption[1] - visual.box[3] <= 0.05 and _x_overlap(visual.box, caption) > 0.3:
                return owner, visual
    return None


def _split_at_captions(
    owner: _Block, owners: list[_Block], alone: list[_Block], style: _Style, pdf: PdfFile
) -> list[_Block]:
    """Cut an area that covers several figures or tables at the captions printed inside it.

    Returns the owners whose area was set. The text of each part is read again from the PDF.
    """
    x0, y0, x1, y1 = owner.box

    def is_inside(box: Box, margin: float = 0.005) -> bool:
        return y0 - margin <= (box[1] + box[3]) / 2 <= y1 + margin and x0 < (box[0] + box[2]) / 2 < x1

    if owner.caption_box is None:
        return []
    # When its own caption is in the middle, a caption just outside the area belongs to one of the parts too.
    own_inside = is_inside(owner.caption_box, -0.01)

    def belongs(other: _Block) -> bool:
        box = other.caption_box
        if other is owner or box is None:
            return False
        touches = -0.01 <= box[1] - y1 <= 0.05 or -0.01 <= y0 - box[3] <= 0.05
        is_free = other in alone or _shared(other.box, owner.box) > 0
        return is_inside(box) or (is_free and own_inside and touches and _x_overlap(box, owner.box) > 0.3)

    others = [o for o in owners if belongs(o)]
    if not others:
        return []
    if owner.kind is ElementKind.FIGURE and style.above[ElementKind.TABLE]:
        # Tables and a figure in one frame: the lines of the tables show where each of them ends.
        near = [o for o in owners if o in alone and o.caption_box and -0.01 <= y0 - o.caption_box[3] <= 0.05]
        tables = {id(o): o for o in (*others, *near) if o.kind is ElementKind.TABLE}
        captions = [o.caption_box for o in owners if o.caption_box]
        areas = {
            key: ruled_area(pdf, o.page, o.caption_box, True, [c for c in captions if c != o.caption_box], [])
            for key, o in tables.items()
            if o.caption_box
        }
        if tables and len(tables) >= len(others) and all(areas.values()):
            for key, table in tables.items():
                table.box, table.text, table.table = areas[key] or table.box, "", None
            owner.box = (x0, max(o.box[3] for o in tables.values()) + 0.003, x1, y1)
            return [owner, *tables.values()]
    stack = sorted([owner, *others], key=lambda o: o.caption_box[1] if o.caption_box else 0)
    captions = [o.caption_box for o in stack if o.caption_box]
    captions_below = captions[0][1] - y0 > 0.04
    found = []
    for number, (item, box) in enumerate(zip(stack, captions, strict=True)):
        if captions_below:
            top, bottom = (captions[number - 1][3] if number else y0), box[1]
        else:
            top, bottom = box[3], (captions[number + 1][1] if number + 1 < len(captions) else y1)
        if bottom - top < 0.03:
            continue
        item.box, item.text, item.table = (x0, top + 0.003, x1, bottom - 0.003), "", None
        found.append(item)
    return found


def _empty_space(owner: _Block, blocks: list[_Block], style: _Style, claimed: list[Box], pdf: PdfFile) -> Box | None:
    """The space between a caption and the text, for figures that were missed because they are vector drawings."""
    caption = owner.caption_box
    assert caption is not None
    solid = [b.box for b in blocks if b not in owner.parts and (_is_body_text(b) or _is_visual(b))] + claimed
    solid = [box for box in solid if box != caption]
    beside = _space_beside(caption, solid)
    if beside and ink_share(pdf, owner.page, beside) > 0.02:
        return beside
    before = _space_before(caption, solid + _equation_rows(blocks)) if owner.kind is ElementKind.FIGURE else None
    if before and ink_share(pdf, owner.page, before) > 0.02 and pdf.has_graphics(owner.page, _bbox(before)):
        return before
    for frame in pdf.frames(owner.page) if owner.kind is ElementKind.FIGURE else []:
        gap = frame[1] - caption[3] if style.above[owner.kind] else caption[1] - frame[3]
        if -0.01 <= gap <= 0.04 and _x_overlap(frame, caption) > 0.5 and not any(_inside(c, frame) for c in claimed):
            return frame  # a prompt or an example printed in a box
    column = [box for box in solid if _x_overlap(box, caption) > 0.1]
    if style.above[owner.kind]:
        bottom = min((box[1] for box in column if box[1] >= caption[3] - 0.01), default=0.94)
        space = (caption[0], caption[3] + 0.004, caption[2], bottom - 0.004)
    else:
        top = max((box[3] for box in column if box[3] <= caption[1] + 0.01), default=0.05)
        space = (caption[0], top + 0.004, caption[2], caption[1] - 0.004)
    if space[3] - space[1] < 0.06 or ink_share(pdf, owner.page, space) < _BLANK:
        return None
    if owner.kind is ElementKind.FIGURE and not pdf.has_graphics(owner.page, _bbox(space)):
        # A figure may consist of text, such as a prompt. A few words are a heading above a list of captions.
        is_drawing = not pdf.is_body_font(owner.page, _bbox(space))
        return space if is_drawing and len(pdf.text_in(owner.page, _bbox(space))) > 300 else None
    return space


def _space_beside(caption: Box, solid: list[Box]) -> Box | None:
    """The space to the right of a narrow caption that stands to the left of its figure."""
    if caption[2] - caption[0] >= 0.35 or caption[0] >= 0.3 or caption[3] - caption[1] < 0.045:
        return None
    x0, y0 = caption[2] + 0.01, caption[1] - 0.004
    if any(box[0] > caption[2] and box[1] < caption[3] - 0.01 and box[3] > caption[1] + 0.01 for box in solid):
        return None
    bottom = min((box[1] for box in solid if box[1] >= caption[3] - 0.01), default=0.94)
    return (x0, y0, 0.96, bottom - 0.01) if bottom - y0 > 0.1 else None


def _equation_rows(blocks: list[_Block]) -> list[Box]:
    """Numbered equations. They end a figure, but are too short to count as running text."""
    rows = []
    for number in [b.box for b in blocks if _EQUATION_NUMBER.search(b.text)]:
        beside = [
            b.box
            for b in blocks
            if not _is_visual(b) and b.box[1] < number[3] and b.box[3] > number[1] and 0 < number[0] - b.box[0] < 0.45
        ]
        rows.append(_union([number, *beside]))
    return rows


def _space_before(caption: Box, solid: list[Box]) -> Box | None:
    """The space to the left of a narrow caption that stands to the right of its figure."""
    if caption[2] - caption[0] >= 0.35 or caption[0] <= 0.5:
        return None
    x0, x1, top = 0.06, caption[0] - 0.005, caption[1] - 0.004
    # Text that flows around the figure starts beside it and gets wider below it.
    left = [box for box in solid if min(box[2], x1) - max(box[0], x0) > 0.5 * (box[2] - box[0])]
    if any(box[1] < caption[3] and box[3] > caption[1] and box[2] - box[0] > 0.2 for box in left):
        return None
    bottom = min((box[1] for box in left if box[1] >= caption[3] - 0.01 and box[2] - box[0] > 0.2), default=0.94)
    return (x0, top, x1, bottom - 0.01) if bottom - top > 0.1 else None


def _find_ruled_tables(pages: dict[int, list[_Block]], unpaired: list[_Block], pdf: PdfFile) -> None:
    """Give a caption without a table the area between the lines printed below it.

    The parser can return two tables that stand side by side as one.
    """
    for owner in [o for o in unpaired if o.kind is ElementKind.TABLE and o.caption_box]:
        blocks = pages[owner.page]
        parts = {id(part) for part in owner.parts}
        captions = [b.caption_box for b in blocks if b.caption_box]
        text = [b.box for b in blocks if _is_body_text(b) and id(b) not in parts]
        assert owner.caption_box is not None
        ruled = ruled_area(pdf, owner.page, owner.caption_box, True, captions, text)
        if ruled is None:
            continue
        for other in blocks:  # the table that was returned with both
            if other.kind is not ElementKind.TABLE or not other.caption_box or _shared(other.box, ruled) == 0:
                continue
            own = ruled_area(pdf, owner.page, other.caption_box, True, [owner.caption_box], text)
            if own and _shared(own, ruled) == 0:
                other.box, other.text, other.table = own, "", None
        owner.box, owner.text = ruled, ""
        place = next((n for n, b in enumerate(blocks) if id(b) in parts), len(blocks))
        blocks.insert(place, owner)
        pages[owner.page] = [b for b in blocks if id(b) not in parts]
        unpaired.remove(owner)


def _pair_across_pages(pages: dict[int, list[_Block]], unpaired: list[_Block], warnings: list[str]) -> None:
    """A figure that fills a page has its caption on the page before or after it."""
    for owner in unpaired:
        waiting = next((b for b in pages.get(owner.page - 1, []) if b.label == owner.label and _is_visual(b)), None)
        if waiting and _ON_NEXT_PAGE.search(waiting.caption):
            waiting.caption, waiting.caption_box, waiting.caption_page = owner.caption, owner.caption_box, owner.page
            parts = {id(part) for part in owner.parts}
            pages[owner.page] = [b for b in pages[owner.page] if id(b) not in parts]
            continue
        for number in (owner.page - 1, owner.page + 1):
            candidates = [b for b in pages.get(number, []) if b.kind is ElementKind.FIGURE and not b.label]
            if candidates and _area(_union([b.box for b in candidates])) > 0.15:
                figure = candidates[0]
                figure.box = _union([b.box for b in candidates])
                pages[number] = [b for b in pages[number] if b is figure or b not in candidates]
                figure.kind, figure.label = owner.kind, owner.label
                figure.caption, figure.caption_box, figure.caption_page = owner.caption, owner.caption_box, owner.page
                parts = {id(part) for part in owner.parts}
                pages[owner.page] = [b for b in pages[owner.page] if id(b) not in parts]
                break
        else:
            warnings.append(f"page {owner.page}: '{owner.label}' has a caption, but its figure or table was not found")


def _restore_body_lines(pages: dict[int, list[_Block]], pdf: PdfFile) -> None:
    """Turn body text that the parser took for a running head back into paragraphs.

    It happens to the first line of a column. A real running head has another font, or comes back on other pages.
    """
    heads = [b for blocks in pages.values() for b in blocks if b.kind is ElementKind.FURNITURE]
    seen = Counter(re.sub(r"[\W\d]+", "", b.text).casefold() for b in heads)
    for block in heads:
        is_repeated = seen[re.sub(r"[\W\d]+", "", block.text).casefold()] > 1
        if len(block.text.split()) >= 6 and not is_repeated and _is_running_text(block.page, block.box, 5, pdf):
            block.kind = ElementKind.PARAGRAPH


def _fit_to_page(blocks: list[_Block], pages: dict[int, list[_Block]], pdf: PdfFile) -> list[_Block]:
    """Extend every figure and table to where its drawing or its rows end, and take in the pieces that lie inside."""
    page = blocks[0].page if blocks else 0
    labelled = [b for b in blocks if _is_visual(b) and b.label]
    captions = [
        b.caption_box
        for near in (page - 1, page, page + 1)
        for b in pages.get(near, [])
        if _is_visual(b) and b.caption_box and (b.caption_page or b.page) == page
    ]
    text = [b for b in blocks if _is_body_text(b) or (not b.in_drawing and _stands_alone(b, blocks))]
    hidden = [b.box for b in blocks if b.kind is ElementKind.FURNITURE]
    # Running heads and feet are often printed on a coloured band as wide as the page.
    head = max((box[3] for box in hidden if box[3] < 0.1 and box[1] < 0.05), default=0.02)
    foot = min((box[1] for box in hidden if box[1] > 0.92), default=0.98)
    hidden += [(0, 0, 1, head + 0.004), (0, foot - 0.004, 1, 1)]

    def is_beside(box: Box, caption: Box) -> bool:
        return abs(box[1] - caption[1]) < 0.02 and (box[2] <= caption[0] or box[0] >= caption[2])

    freed: dict[int, list[_Block]] = {}
    for block in sorted(labelled, key=lambda b: b.box[1]):
        parsed = block.box
        others = captions + [b.box for b in labelled if b is not block]
        running = [b.box for b in text if block.kind is ElementKind.FIGURE or not _is_row(b, block, pdf)]
        barriers = others + running + hidden[-2:]
        if block.caption_box and is_beside(block.box, block.caption_box):
            barriers.append((0, 0, 1, block.caption_box[1] - 0.008))  # both start below the head of the page
        is_here = (block.caption_page or page) == page
        if block.caption_box and is_here and _inside(block.caption_box, block.box):
            _cut_out_caption(block, [c for c in others if c != block.caption_box], pdf)
        if block.kind is ElementKind.TABLE and block.caption_box and is_here:
            # The cells of a table are mostly set smaller than the running text.
            in_body_font = [b for b in running if _is_running_text(page, b, 0, pdf)]
            barriers += _use_rules(block, [c for c in others if c != block.caption_box], in_body_font, pdf)
        larger = grow(pdf, page, block.box, barriers, hidden)
        if block.text and block.kind is ElementKind.TABLE:
            _add_missing_rows(block, larger, pdf)
        block.box = larger
        if block.kind is ElementKind.TABLE and _area(larger) < 0.8 * _area(parsed):  # the parser had read text into it
            known = [b.box for b in blocks if b is not block] + captions + hidden + [block.box]
            freed[id(block)] = [
                _printed_block(page, region, lines)
                for region, lines in pdf.text_blocks(page, _bbox(parsed))
                if not any(_shared(region.as_tuple(), box) > 0.3 * _area(region.as_tuple()) for box in known)
            ]

    def is_part(block: _Block) -> bool:
        if block in labelled or block.kind is ElementKind.FURNITURE or _is_body_text(block):
            return False
        return any(_inside(block.box, owner.box) for owner in labelled)

    output = []
    for block in blocks:
        if not is_part(block):
            output += [block, *freed.get(id(block), [])]
    return output


def _cut_out_caption(block: _Block, others: list[Box], pdf: PdfFile) -> None:
    """Take the caption out of a picture that includes it: keep the side with a table or more printed on it."""
    assert block.caption_box is not None
    x0, y0, x1, y1 = block.box
    left, top, right, bottom = block.caption_box
    if bottom - top > 0.5 * (y1 - y0) or bottom - top > right - left:  # on a sideways page nothing can be cut off
        return
    sides: list[Box] = [(x0, y0, x1, top - 0.002), (x0, bottom + 0.002, x1, y1)]
    if block.kind is ElementKind.TABLE and ruled_area(pdf, block.page, block.caption_box, True, others, []):
        block.box = sides[1]
        return
    block.box = max(sides, key=lambda side: ink_share(pdf, block.page, side) * _area(side))


def _is_row(block: _Block, table: _Block, pdf: PdfFile) -> bool:
    """Whether a block of text beside or below a table is in truth one of its rows: its lines are cut into columns."""
    text = block.box
    x0, _, x1, _ = table.box
    if len(block.text) > 400:
        return False
    if min(x1, text[2]) - max(x0, text[0]) < 0.5 * (text[2] - text[0]):
        return False
    lines = pdf.layout_text(table.page, _bbox((min(x0, text[0]), text[1], max(x1, text[2]), text[3]))).splitlines()
    # On a page in two columns, ordinary lines have one gap.
    wanted = 1 if x1 - x0 < 0.5 else 2
    cells = [line.split(" | ") for line in lines]
    rows = [c for c in cells if len(c) > wanted and sum(len(cell.split()) for cell in c) <= 6 * len(c)]
    return len(rows) >= 0.4 * len(lines) > 0


def _is_running_text(page: int, box: Box, more_than: int, pdf: PdfFile) -> bool:
    """Whether ``box`` holds paragraphs and not cells or notes, by its font and number of words."""
    fonts = pdf.body_fonts
    font = pdf.main_font(page, _bbox(box))
    words = len(pdf.text_in(page, _bbox(box), margin=0).split())
    return (font in fonts[:1] and words > more_than) or (font in fonts and words > 150)


def _use_rules(block: _Block, captions: list[Box], text: list[Box], pdf: PdfFile) -> list[Box]:
    """Correct the area of a table with the lines printed above and below it.

    Returns the areas around it that hold running text, which the parser may have read into the table.
    """
    assert block.caption_box is not None
    is_above = block.caption_box[1] <= block.box[1]
    ruled = ruled_area(pdf, block.page, block.caption_box, is_above, captions, text)
    if ruled is None or _shared(ruled, block.box) < 0.3 * min(_area(ruled), _area(block.box)):
        return []
    joined = _union([ruled, block.box])
    covers_text = any(
        _shared(b, joined) > max(_shared(b, ruled), _shared(b, block.box)) + 0.3 * _area(b) for b in captions + text
    )
    page = block.page
    x0, y0, x1, y1 = joined
    strips = [(x0, y0, x1, ruled[1]), (x0, ruled[3], x1, y1), (x0, y0, ruled[0], y1), (ruled[2], y0, x1, y1)]
    strips = [strip for strip in strips if _area(strip) > 0 and _is_running_text(page, strip, 40, pdf)]
    covers_text = covers_text or bool(strips)
    outside = ink_share(pdf, page, joined) * _area(joined) - ink_share(pdf, page, ruled) * _area(ruled)
    is_empty = outside < 0.01 * (_area(joined) - _area(ruled))
    area = ruled if covers_text or is_empty or _area(ruled) > 0.5 * _area(block.box) else joined
    if block.text and _area(area) < 0.8 * _area(block.box):
        block.text, block.table = "", None  # the parser mixed running text into the table; read it from the page
    elif block.text:
        _add_missing_rows(block, area, pdf)
    block.box = area
    return strips


def _stands_alone(block: _Block, blocks: list[_Block]) -> bool:
    """A heading or a short paragraph of the running text."""
    if _is_visual(block) or block.kind is ElementKind.FURNITURE:
        return False
    return len(block.text) > (5 if block.kind is ElementKind.HEADING else 20) and not _is_fragment(block, blocks)


def _add_missing_rows(block: _Block, larger: Box, pdf: PdfFile) -> None:
    """Add the printed lines that the parser left out of a table to its text."""
    x0, y0, x1, y1 = larger
    above = pdf.layout_text(block.page, _bbox((x0, y0, x1, block.box[1])))
    below = pdf.layout_text(block.page, _bbox((x0, block.box[3], x1, y1)))
    block.text = "\n".join(filter(None, (above, block.text, below)))


def _starts_back_matter(block: _Block) -> bool:
    """Whether the block begins the notes around a reference list, such as "Publisher's note" at the foot of a page."""
    return block.text[:1].isupper() and bool(_BACK_MATTER.match(block.text))


def _strayed_into_references(text: str) -> bool:
    """Whether a paragraph among the entries is body text, from a column read in the wrong order."""
    parts = [text[start:end] for start, end in entry_ranges(text)]
    return (
        len(text) > 250
        and not any(is_entry(part) or is_rest_of_entry(part) or _REFERENCE_ITEM.match(part) for part in parts)
        and not _REFERENCE_LINE.search(text)
    )


def _references_continue(following: list[_Block]) -> bool:
    """Whether a list goes on after a note that stands between two of its columns or pages."""
    texts = [block.text for block in following[:40] if block.kind in (ElementKind.PARAGRAPH, ElementKind.REFERENCE)][
        :15
    ]
    alike = sum(bool(is_entry(text) or is_rest_of_entry(text) or _REFERENCE_ITEM.match(text)) for text in texts)
    return alike >= 3 and alike >= 0.3 * len(texts)


def _mark_unheaded_references(blocks: list[_Block]) -> None:
    """Find reference lists without a "References" heading: three entries in a row start one, a real heading ends it."""
    run: list[_Block] = []
    entries = 0

    def finish() -> None:
        if entries >= 3:
            for item in run:
                item.kind = ElementKind.REFERENCE

    for block in blocks:
        if _is_visual(block) or block.kind is ElementKind.FURNITURE or _starts_back_matter(block):
            continue
        parts = [block.text[start:end] for start, end in entry_ranges(block.text)]
        found = sum(is_entry(part) for part in parts)
        body = sum(len(part) for part in parts if len(part) > 300 and not is_entry(part) and not is_rest_of_entry(part))
        belongs = 10 * body <= len(block.text) and (
            (found and found >= 0.5 * len(parts))
            or bool(run and (_REFERENCE_LINE.search(block.text) or _REFERENCE_ITEM.match(block.text)))
            or bool(run and is_rest_of_entry(block.text))
        )
        if belongs and block.kind is not ElementKind.TITLE:
            run.append(block)
            entries += found
        else:
            finish()
            run, entries = [], 0
    finish()


def _label_slug(label: str) -> str:
    """'Figure 2' gives 'fig-2'; 'Extended data Table 1' gives 'tab-extended-data-1'."""
    kind = "tab" if _label_kind(label) is ElementKind.TABLE else "fig"
    rest = re.sub(r"\b(Figure|Table)\b", "", label)
    return f"{kind}-{re.sub(r'[^A-Za-z0-9]+', '-', rest).strip('-')}"


def normalise(paper_id: PaperId, middle: dict[str, Any], pdf: PdfFile) -> tuple[list[DocumentElement], list[str]]:
    """Return the elements of a paper in reading order, and notes about anything doubtful."""
    warnings: list[str] = []
    pages: dict[int, list[_Block]] = {}
    unpaired: list[_Block] = []
    for raw_page in middle["pages"]:
        page = raw_page["page_idx"] + 1
        on_page = [_read_block(page, n, raw) for n, raw in enumerate(raw_page.get("blocks", []))]
        for block in list(on_page):
            on_page += [_Block(page, block.index, "text", box, text) for text, box in block.other_captions]
        on_page = _undo_false_tables(on_page, pdf)
        for block in on_page:
            block.is_sentence = not _is_visual(block) and pdf.is_sentence(block.text)
            block.in_drawing = not _is_visual(block) and not pdf.is_body_font(page, _bbox(block.box))
        if on_page:
            pages[page] = on_page
        elif len(pdf.words(page)) > 5:
            warnings.append(f"page {page}: the parser returned nothing, but the PDF has text there")
    _restore_body_lines(pages, pdf)
    style = _Style.of(pages, pdf)
    pages = {page: _pair_captions(on_page, pdf, unpaired, style) for page, on_page in pages.items()}
    _find_ruled_tables(pages, unpaired, pdf)
    _pair_across_pages(pages, unpaired, warnings)
    for page in pages:
        pages[page] = _fit_to_page(pages[page], pages, pdf)
    blocks = [block for page in sorted(pages) for block in pages[page]]

    _mark_unheaded_references(blocks)
    elements: list[DocumentElement] = []
    used: dict[str, int] = {}
    headings: list[tuple[int, str]] = []
    in_references = False
    before_references: list[tuple[int, str]] = []
    for order, block in enumerate(blocks):
        if in_references and block.kind is ElementKind.HEADING and _REFERENCE_LINE.search(block.text):
            block.kind = ElementKind.REFERENCE
        after_references = in_references or (elements and not headings)
        if after_references and block.kind is ElementKind.PARAGRAPH and _SECTION_NAME.match(block.text):
            block.kind, block.level = ElementKind.HEADING, 1  # "Methods" after the references, as Nature prints it
        section = headings
        if block.kind is ElementKind.HEADING:
            if _REFERENCES.match(block.text):
                before_references = headings
            headings = [(level, text) for level, text in headings if level < block.level]
            headings.append((block.level, block.text))
            section = headings
            in_references = bool(_REFERENCES.match(block.text)) or (
                in_references and not _BACK_MATTER.match(block.text) and bool(_REFERENCE_ITEM.match(block.text))
            )
        elif in_references and block.kind in (ElementKind.PARAGRAPH, ElementKind.LIST):
            if _starts_back_matter(block):
                in_references = _references_continue(blocks[order + 1 :])
                if not in_references:
                    headings = section = []
            elif _strayed_into_references(block.text):
                section = before_references
            else:
                block.kind = ElementKind.REFERENCE

        element_id: ElementId
        if _is_visual(block) and block.label:
            element_id = f"{paper_id}-{_label_slug(block.label)}"
        elif _is_visual(block):
            stem = "tab" if block.kind is ElementKind.TABLE else "fig"
            element_id = f"{paper_id}-{stem}-p{block.page:03d}-b{block.index:03d}"
        else:
            number = block.index
            while (element_id := f"{paper_id}-p{block.page:03d}-b{number:03d}").lower() in used:
                number = max(number + 1, 500)  # text that was taken out of another block has its number too
        used[element_id.lower()] = used.get(element_id.lower(), 0) + 1
        if used[element_id.lower()] > 1:
            element_id = f"{element_id}-part{used[element_id.lower()]}"

        box = _bbox(block.box)
        text = block.text
        if _is_visual(block) and not text:
            # Axis labels, legends and loose cells, so that values read from the image can be checked against them.
            text = pdf.layout_text(block.page, box)
        element = DocumentElement(
            element_id=element_id,
            paper_id=paper_id,
            kind=block.kind,
            order=order,
            region=PageRegion(page=block.page, page_label=pdf.page_info(block.page).page_label, bbox=box),
            text=text,
            section_path=[t for _, t in section] if block.kind is not ElementKind.TITLE else [],
            label=block.label,
            caption=block.caption or None,
            footnote=block.footnote or None,
            table=block.table if block.kind is ElementKind.TABLE else None,
            continues_previous=block.continues,
            text_match=pdf.text_match(block.page, box, text) if text else None,
        )
        if block.caption_box:
            where = block.caption_page or block.page
            element.caption_region = PageRegion(
                page=where, page_label=pdf.page_info(where).page_label, bbox=_bbox(block.caption_box)
            )
        elements.append(element)
    return elements, warnings
