# Figures and tables

## Commands

Start Qdrant with `docker compose up -d` and ingest the papers first. These commands work the same on Windows.

| Command | What it does |
|---|---|
| `uv run python -m mari.multimodal.check` | Asks the vision model 21 questions about 15 real figures and tables with known answers. Needs the API key, not the databases. Run this first. |
| `uv run python -m mari.multimodal.build` | Embeds every figure and table and switches search to the new index. Unchanged images are not embedded again. |
| `uv run python -m mari.multimodal.compare_search` | Compares caption search, image search and both on the ingested papers. No API key and no annotation needed. |

`check` also shows whether DeepSeek accepts JSON output together with an image, which its documentation does not say. If it
refuses, the program asks for JSON in plain text by itself.

`check` scores the short answer alone, not the description. An answer that gives several values, or names a wrong candidate
first, is wrong. The rules are strict, so read the answers marked WRONG: a few may only be worded in an unexpected way.

## Search

1. **Image:** SigLIP turns the picture and the question into vectors in one space (cosine).
2. **Caption:** BM25 over the label, caption, notes and table text. "MIMIC-CXR" also matches "MIMIC CXR".
3. **Fusion:** weighted reciprocal rank fusion, k = 10, caption 1.0, image 0.5.

`index_version` is a hash of the elements, their images and the model name, followed by the fusion settings.

### Why SigLIP base (patch 16, 384 pixels)

Three models were compared on 717 figures from the 136 papers, using the original weights published by their authors.
Queries were 625 sentences in which authors refer to a figure, with the reference removed, and 32 descriptions of figures
that came with the papers. Figures were found among all 717. Tables were not part of this comparison.

| Search by image only | Sentences: MRR | R@5 | R@10 | Descriptions: MRR | R@5 |
|---|---|---|---|---|---|
| CLIP ViT-B/32 (LAION-400M) | 0.101 | 0.128 | 0.170 | 0.429 | 0.562 |
| SigLIP 2 base 384 | 0.197 | 0.251 | 0.334 | 0.566 | 0.656 |
| **SigLIP base 384** | **0.278** | **0.352** | **0.430** | **0.722** | **0.906** |

SigLIP is ahead of the newer SigLIP 2 by 0.081 MRR on the sentences (95% interval 0.058 to 0.104, bootstrap over papers).
On the 68 papers that no test question uses, the difference is 0.064 (0.032 to 0.096). Padding images to a square instead
of stretching them made SigLIP 2 slightly worse (0.189), so images are stretched, as in training.

### Why the image counts half

Measured on the 68 papers that no test question uses (308 sentences, 32 descriptions):

| | Sentences: MRR | R@5 | R@10 | Descriptions: MRR | R@5 |
|---|---|---|---|---|---|
| Caption only | 0.575 | 0.666 | 0.708 | 0.615 | 0.656 |
| Both, image weight 0.5 | 0.547 | 0.682 | 0.756 | 0.696 | 0.750 |
| Both, image weight 1.0 | 0.495 | 0.679 | 0.760 | 0.772 | 0.906 |

With the usual k = 60 and equal weights, MRR on all sentences fell from 0.599 (caption only) to 0.455. The sentences
favour captions, because authors repeat their own words. The descriptions favour images, but there are only 32, and they
are machine generated. The weight of 0.5 is a compromise between the two and not a proven optimum.

### On the parsed papers

`compare_search` on all 1,411 figures and tables that the parser cut out, with 1,003 sentences as queries:

| | Figures: MRR | R@5 | R@10 | Tables: MRR | R@5 | R@10 |
|---|---|---|---|---|---|---|
| Captions and table text | 0.573 | 0.699 | 0.758 | 0.494 | 0.606 | 0.673 |
| Images | 0.212 | 0.289 | 0.361 | 0.161 | 0.206 | 0.278 |
| Both | 0.535 | 0.719 | 0.787 | 0.457 | 0.606 | 0.686 |

Adding the images puts slightly more targets into the first five and ten, and fewer in first place. Do not expect a large
gain from image search alone in E5. The run used the processor; the full index took about 15 minutes on four cores. A
build that is stopped continues where it was.

## Reading

`VlmInterpreter.read` returns the interpretation, whether the image answers the question, and the usage of every call.

- The model receives the image, the caption and, for a table, its cells as text. Paper text is fenced as untrusted data.
- DeepSeek reduces an image to about 1.7 million pixels. Larger crops are therefore sent whole and in up to four parts.
- Tables printed sideways are turned upright first.
- Every value is marked as printed or estimated. Estimates are shown with "≈".

## Checking what was read

No model takes part. Each value gets one of four results:

| Result | Meaning |
|---|---|
| **matched** | The text gives this value for the thing the model named. |
| **mismatched** | The text gives another value for it. |
| **printed** | The value stands inside the figure, but nothing shows what it belongs to. This is no confirmation. |
| **unchecked** | There is nothing certain to compare with. This says nothing about the value. |

**A table value or word** is compared with its own cell only. For numbers, the cell comes from the parser, and separately
from the position of the words on the PDF page. If the two disagree, the value stays unchecked.

- Numbers are compared in order. The bound of an interval is not accepted as the value.
- 81% and 0.81 are equal, as are 0.812 and 0.81. 0.81% and 0.81 are not, unless the row or column name says "%".
- "LLaVA" is not accepted for the row "LLaVA-Med", nor "GPT-4 Turbo" for the row "GPT-4".
- If the header row was cut off, the first row of results is not used as a header, and the model is told so.

**A figure value** is compared with the caption and with sentences that cite the figure, then with other sentences and
tables of the paper. A sentence counts only if it gives this value for the complete name. In "0.90 at Bedford and 0.85 at
Yeovil", 0.90 is not confirmed for Yeovil. Sentences that compare ("better than", "respectively") are not used.

### How well the table check works

Measured on the parsed PDFs of an earlier version, before the areas of the tables were corrected, with a separate checking script. Values and names come from the publishers' XML: up to eight numbers from each of 384 tables. The rules were written while looking at these papers, so new papers may do worse.

| What the check was given | Number | matched | mismatched | unchecked |
|---|---|---|---|---|
| the right value | 3,016 | 59.2% | 0.4% | 40.4% |
| a misread digit | 3,012 | 0.0% | 52.1% | 47.9% |
| the value of another row | 2,944 | 0.2% | 51.9% | 47.9% |
| the value of another column | 2,690 | 0.4% | 50.2% | 49.4% |
| a bound or standard deviation as the value | 928 | 0.1% | 2.6% | 97.3% |
| "%" added to a fraction | 1,252 | 1.0% | 1.6% | 97.4% |
| the right value for a row name with "Turbo" added | 3,016 | 0.0% | 0.0% | 100% |

Before the stricter rules, 62.8% of the right values were matched, but so were 54% of the bounds, 64% of the values with a
wrong "%" and 60% of the changed row names. The parser returns about half of the tables without cells. There, 45% of the
right values are confirmed from the page layout; with cells it is 73%. A lost minus sign is not always noticed: the PDF
text of 3 of 18 such values lacks it too.

The word of another row was never matched (1,816 tries in 83 tables). The rules for sentences have no such measurement,
because there is no list of right answers for the figures. They are covered by tests only.

## Limits

- `VlmInterpreter` ran on all 1,411 parsed figures and tables without an error, but with stand-in answers. DeepSeek's own
  accuracy is unknown until `check` has been run.
- **Most charts cannot be checked against text inside the figure.** Of 856 parsed figures, 236 (28%) contain text in the
  PDF and 185 (22%) contain numbers other than an axis scale. Values in the others are confirmed only when the caption, the
  text or a table repeats them.
- A number that stands in the figure is reported as "printed", never as "matched": the bar it belongs to is not checked.
- The table test uses the names printed in the paper. A model that rewords a row label gets more "unchecked" results.
- The expected answers for tables in `check_cases` were confirmed against the publishers' XML.
- The check questions show whether the model is usable. They do not measure its accuracy.

## Integration notes

- `mari.multimodal` exports `SiglipEmbedder`, `QdrantVisualRetriever`, `VlmInterpreter` and `VisualIndexMissing`. The first
  two have `from_settings`, and so does the interpreter.
- The first search loads the model, which takes a few seconds, and downloads about 800 MB the first time. Run `build`
  before starting the MCP server, or the first tool call can time out.
- `VisualSearchRequest.kinds` accepts "figure" and "table". Anything else is a `ValueError`.
- `VisualIndexMissing` is a `ConnectionError`, so the tools report "unavailable" when nothing has been indexed.
- `VisualReadingResult.answer` holds the model's answer alone. The description of the interpretation adds what it saw.
- An unreadable element raises `LLMError` with code `no_image`.
