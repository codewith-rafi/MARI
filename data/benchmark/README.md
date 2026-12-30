# Benchmark

100 test questions and 20 development questions about corpus version 1.0.

The question files are not in this repository. They quote paper text. This page describes the set.

| Type | Test | Development |
|---|---|---|
| Text | 20 | 4 |
| Table | 20 | 4 |
| Figure | 20 | 4 |
| Cross-paper | 20 | 4 |
| Multi-hop graph | 10 | 2 |
| Unanswerable | 10 | 2 |

## Files

- `test.jsonl`, `dev.jsonl`: one question per line, in the platform's `BenchmarkQuestion` format.
- `annotations.jsonl`: extra notes per question: table cells used, what was read from each figure, graph entities, the word search behind each unanswerable question, `second_check`, and `revision`.
- `scripts/validate_benchmark.py`: checks the evidence against the PDFs. That script is not in this repository.

## Rules

- Tune prompts and retrieval on `dev.jsonl` only. No paper is used as evidence in both sets. The system still searches the whole corpus in both cases.
- After the test set has been used for a score, do not change its questions without giving it a new version.
- For unanswerable questions the right response is to say that the corpus does not contain the answer.

## Review

A question is approved only when a person has checked it and recorded their name. 26 questions, 20 test and 6 development, are marked `second_check` for an independent second reader.

## Automatic checks

Each quote is on its stated page, each table cell is on its stated page, each figure caption is on its stated page, all papers are in the corpus, and the two sets share no evidence papers. These checks do not show that an expected answer is right.

## Changes

On 2026-12-26, 55 questions were changed, 27 of them in the wording. No paper moved between the test and development sets.

## Known limits

- `test-figure-03`, `test-figure-08` and `test-figure-11` can be answered mostly from text or a table, so they say little about whether figures help.
- Bar heights without printed values are estimates, written as "about". Accept close values.
- The figure captions were compared with the answers, and questions whose answer the caption gave away were replaced. In a few cases the article text also mentions part of the answer.
- Unanswerable questions rest on a word search in the named paper, not on a reading of supplementary files.
- The citation question depends on references matched by identifier, then checked by title. A paper that cites a preprint under another title could be missed.
- Many questions use well-known papers, so a language model may know some answers without retrieval. The no-retrieval baseline will show how many.
