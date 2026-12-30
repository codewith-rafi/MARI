# Ingestion quality

Measured on 2026-12-26 on all 136 papers (2,264 pages) with MinerU 4.5.2, tier `flash`. The reference is the publishers' own
XML. Repeat it with `uv run mari corpus quality`.

| | Found or correct |
|---|---|
| Labelled figures found | 788 of 792 (99.5%) |
| Labelled tables found | 498 of 501 (99.4%) |
| Captions correct | 1,187 of 1,233 (96.3%) |
| Paragraphs found | 7,547 of 7,625 (99.0%) |

The rules that repair the parser's output were written while looking at these same papers, so new papers may do worse.

**What the numbers mean.** "Found" means that an element with the right label exists. A caption is correct when it has at
least 85% of the words in the XML. Neither says that the marked area of a figure is right. A test looks at the areas of all
papers: none is blank, and no two labels share one. All 63 pages with figures and tables that the benchmark uses were also
checked by eye. The right area of the others has not been measured.

## What is repaired after MinerU

- captions left as ordinary text, captions in two columns, and captions printed on the next page
- figures returned as separate panels, and areas that cover two figures
- figures and tables of which the parser marked only a part. The area grows over the drawing until white space, a caption
  or running text. Tables follow the lines printed above and below them (`ingestion/regions.py`)
- running text that the parser read into a table. It returns to the body
- sentences such as "Figure 4D shows ..." taken for captions
- title pages and two-column pages taken for tables, which would mix the lines of the columns
- pages with more than 2 MB of drawing commands: MinerU gets a copy without the drawings. One such paper needed more than 11 GB
  of memory before and about 0.4 GB after. Figures are always cropped from the original PDF
- reference lists without a "References" heading. Every paper now has a recognised list. Its entries are searchable in
  passages of their own, under the section "References", and long lists are cut between entries
- Methods sections and other body text that are printed or read after the references. They return to the body

## Known gaps

- About 20 tables continue on another page or are printed as an image. Their marked area does not show every value. The
  papers' notes say "text differs from the PDF" for them.
- In a few papers the parser joined or scrambled the lines of a reference list. There a passage can start inside an entry
  (about 20 of 1,490 reference passages), and in PMC13280722 whole pages are one block, so body text and entries stay mixed.
- PMC13015684 prints its figures at the end with only "Figure 3a" beside them. Those figures are not joined to their
  captions. No benchmark question uses this paper.
- With `flash`, most tables are stored as lines of text with ` | ` between columns, not as cells. Checks of table
  values then use the positions of the words on the PDF page (docs/MULTIMODAL.md). The tiers `basic` and `standard`
  recognise more cells, but were not tested.
- Scanned PDFs are not read with `flash`. The corpus has none.
- Token counts are estimates from the number of characters.
