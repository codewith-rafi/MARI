# Reproducibility

This file lists the pins and the rebuild steps for this repository. It does not list experiment scores. Those scores are not stored here.

## Pins

| Item | Value |
|---|---|
| Python | 3.12 |
| Python lockfile | `uv.lock` |
| Frontend lockfile | `frontend/package-lock.json` |
| Node.js | 22.13 or newer |
| Docker uv | `uv==0.11.32` |
| PostgreSQL | `postgres:18.7` |
| Qdrant | `qdrant/qdrant:v1.21.0` |
| Neo4j | `neo4j:5.26.35-community` |
| Phoenix | `arizephoenix/phoenix:23.3.0` |
| MinerU | `mineru==4.5.2` |
| ModelScope helper | `modelscope==1.40.3` |
| Text embedding | `BAAI/bge-m3` |
| Reranker | `BAAI/bge-reranker-v2-m3` |
| Image embedding | `google/siglip-base-patch16-384` |
| Hosted LLM and VLM | `deepseek-flash` |
| Prompt set | `v1` |
| Evaluation seed | `20261225` |
| Corpus | version `1.0`, frozen on `2026-12-25` |

The local model download records the model name and source. It does not pin a Hugging Face revision.

DeepSeek can change the weights behind `deepseek-flash` without changing the name. Evaluation stores the served version with each answer.

## Rebuild

1. Copy `.env.example` to `.env` and fill in the key and passwords.
2. `uv sync`
3. `docker compose up -d`
4. `uv run mari models download`
5. `uv run mari corpus download`
6. `uv run mari corpus ingest --semantic` or `uv run mari corpus ingest`
7. `uv run mari index passages`
8. `uv run mari index figures`
9. `uv run mari index graph`
10. In `frontend`: `npm ci` and `npm run build`

Use one chunking rule for every later experiment. The rule is stored with the ingest results.

Parser output is not in this repository, so ingest reparses the PDFs.

## What a campaign freezes

A campaign stores and later checks:

`corpus_version`, `corpus_sha256`, `index_version`, `graph_version`, `llm`, `vlm`, `text_embedding`, `reranker`, `visual_embedding`, `visual_index_version`, `chunking`, `code_version`, `prompt_hashes`, and `model_settings`.

`code_version` hashes the program source. Line endings do not change that hash.

## Benchmark

A full evaluation rerun needs the private question files. They are not in this repository. [`data/benchmark/README.md`](data/benchmark/README.md) mentions `scripts/validate_benchmark.py`, and that script is not in this repository either.
