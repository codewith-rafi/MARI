# Notice

This repository holds the MARI source code. It does not hold the papers.

The MARI source is licensed under the [MIT License](LICENSE). Third-party software, papers, and figure crops keep their own licences.

## Not included

- PDF and XML files for the 136 papers
- MinerU parser output
- Model weights
- Benchmark `dev.jsonl`, `test.jsonl`, and `annotations.jsonl`
- `.env` and API keys

Download the papers with:

```powershell
uv run mari corpus download
```

That command checks each file against `data/corpus/manifest.json`.

## PyMuPDF

MARI uses PyMuPDF, which is AGPL-3.0. A public service built on this code would have to publish its source.

## Papers

The corpus manifest lists 136 papers from PubMed Central. 58 of them are non-commercial. 53 of those also forbid changed copies.

Do not add those PDFs, XML files, parser output, or figure crops to this repository. Do not publish figures from papers whose licence forbids derivatives.

## Vision-check images

`src/mari/multimodal/check_cases/` keeps cropped figures and tables only from papers whose corpus record allows derivatives. One crop from a CC BY-NC-ND paper is left out.

## Architecture figure

`docs/assets/architecture.png`, `architecture.svg`, and `architecture.pdf` include a cropped and highlighted example from Meddeb et al., *npj Digital Medicine* 8:666 (2025), https://doi.org/10.1038/s41746-025-02047-6. The paper is CC BY 4.0. The corpus record allows derivatives.

## Benchmark

[`data/benchmark/README.md`](data/benchmark/README.md) describes the questions. The question files quote paper text and stay outside this repository.
