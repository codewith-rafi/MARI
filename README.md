<div align="center">

# MARI: Multimodal Agentic Research Intelligence

**Answers questions over 136 medical AI papers. Every claim cites a passage, figure, or table and opens the PDF at that place.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-workflow-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![React](https://img.shields.io/badge/React-interface-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Overview](#overview) •
[Architecture](#architecture) •
[Conditions](#conditions) •
[Getting started](#getting-started) •
[Configuration](#configuration) •
[Evaluation](#evaluation) •
[Licence](#licence)

</div>

---

## Overview

MARI is a question-answering system for a frozen set of medical AI papers. A reader asks a question. The system searches the papers, can read figures and tables, writes an answer, and attaches a citation to each claim.

The parts can be switched on one at a time, so their effect can be measured:

- text retrieval
- reranking
- a knowledge graph
- figure and table reading
- claim checking

This repository contains the source code, tests, docs, lockfiles, and the corpus manifest. It does **not** contain the papers, parser output, model weights, or the private benchmark question files.

## Architecture

<p align="center">
  <img src="docs/assets/architecture.png" alt="MARI architecture: answering a question through the LangGraph workflow, MCP tools, and the offline evidence base" width="100%">
</p>


| Layer | Role |
|---|---|
| React | Ask a question, follow a run, open a citation in the PDF |
| FastAPI | HTTP API, files, event stream |
| LangGraph | Plan, gather evidence, write, check, and pause for review |
| MCP | Typed tools over search, papers, and the graph |
| PostgreSQL | Papers, provenance, runs, and results |
| Qdrant | Passage and image search |
| Neo4j | Verified graph relationships |

Details: [Architecture](docs/ARCHITECTURE.md).

## Conditions

Each condition adds one part to the one before it. S1 uses the same tools and budget as E6, with one agent instead of five roles.

| ID | Name | What it adds |
|---|---|---|
| E0 | Direct LLM | No retrieval |
| E1 | Dense text RAG | Dense passage search |
| E2 | Hybrid RAG | BM25 with dense search |
| E3 | Hybrid + rerank | Reranker |
| E4 | E3 + graph | Knowledge graph |
| E5 | E4 + multimodal | Figures and tables as images |
| E6 | E5 + verification | Claim checking |
| S1 | Single agent | Same tools as E6, one agent |

Measured campaign scores are not stored in this repository.

## Getting started

### Requirements

| Component | Version or need |
|---|---|
| Python | 3.12 |
| Node.js | 22.13 or newer, to build the interface |
| uv | current release |
| Docker | PostgreSQL, Qdrant, and Neo4j |
| Disk | about 40 GB |
| Key | a DeepSeek API key |
| Memory | databases use up to about 3 GB |

### 1. Clone and install

```powershell
git clone https://github.com/codewith-rafi/MARI.git C:\mari
cd C:\mari
uv sync
```

On a machine with an NVIDIA card:

```powershell
uv run python scripts/use_gpu.py
```

If that script fails, MARI still runs on the processor.

### 2. Settings

```powershell
Copy-Item .env.example .env
notepad .env
```

- Put the DeepSeek key in `MARI_LLM__API_KEY` and `MARI_VLM__API_KEY`.
- Replace the example database passwords. Use letters and digits only.
- If Hugging Face does not open, set `MARI_MODEL_SOURCE=modelscope`.

### 3. Databases and models

```powershell
docker compose up -d
uv run mari models download
uv run mari models check
```

The local models are about 6 GB: `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, and `google/siglip-base-patch16-384`.

### 4. Papers and indexes

```powershell
uv run mari corpus download
uv run mari corpus ingest --semantic
uv run mari index passages
uv run mari index figures
```

`corpus download` fetches missing PDFs and XML from PubMed Central and checks the checksums in `data/corpus/manifest.json`. This clone has no parser output, so ingest reparses the PDFs with MinerU 4.5.2.

`--semantic` needs the text model. Leave it out to cut passages by length. Use the same rule for every later experiment.

### 5. Knowledge graph

This step calls the language model and costs money. Try three papers first.

```powershell
uv run mari index graph --dry-run
uv run mari index graph --limit 3
uv run mari index graph
```

### 6. Build the interface and start

```powershell
cd frontend
npm ci
npm run build
cd ..
uv run mari check
uv run mari start
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

To look at the interface without the backend:

```powershell
cd frontend
npm ci
npm run sample
```

Sample mode uses invented papers and answers. It is marked as a sample on every page.

## Configuration

The main settings live in `.env`. A template is in [`.env.example`](.env.example).

| Setting | Default | Purpose |
|---|---|---|
| `MARI_LLM__MODEL` | `deepseek-flash` | Answering model |
| `MARI_VLM__MODEL` | `deepseek-flash` | Figure and table model |
| `MARI_MODEL_DEVICE` | `auto` | `cpu`, `cuda`, or `auto` |
| `MARI_MODEL_SOURCE` | `huggingface` | `huggingface`, `hf-mirror`, or `modelscope` |
| `MARI_API_TOKEN` | empty | Set this before exposing the API |

Experiment files are in [`configs/experiments/`](configs/experiments/). Pins and rebuild steps are in [Reproducibility](REPRODUCIBILITY.md).

## Evaluation

```powershell
uv run mari tools
uv run python -m mari.evaluation --help
```

Run the tool server in a second window before an experiment. The order of checks, runs, grading, and rating is in [Evaluation](docs/EVALUATION.md).

The question set is described in [`data/benchmark/README.md`](data/benchmark/README.md). The question files themselves are not in this repository.

Without a key, this command writes a sample evaluation summary from invented answers:

```powershell
uv run python -m mari.evaluation demo --split dev
```

## Tests

```powershell
uv run pytest
uv run pytest -m services
```

The second command needs the databases from `docker compose`.

Frontend checks:

```powershell
cd frontend
npm run check
```

## If something does not work

| Problem | What to do |
|---|---|
| A model does not download | Set another `MARI_MODEL_SOURCE` and try again |
| A database refuses the password | The password was changed after the first start. `docker compose down -v` deletes the databases |
| Docker Desktop is closed | Start it, then run `docker compose up -d --wait` |
| Anything else | `uv run mari check` |

## Documents

[Architecture](docs/ARCHITECTURE.md) ·
[Components](docs/COMPONENTS.md) ·
[Ingestion](docs/INGESTION.md) ·
[Search and graph](docs/RETRIEVAL_AND_GRAPH.md) ·
[Figures and tables](docs/MULTIMODAL.md) ·
[Agents and MCP](docs/AGENTS_AND_MCP.md) ·
[Evaluation](docs/EVALUATION.md) ·
[Contracts](docs/CONTRACTS.md) ·
[Interface](frontend/README.md) ·
[Reproducibility](REPRODUCIBILITY.md) ·
[Notice](NOTICE.md)

## Licence

The MARI source is under the [MIT License](LICENSE).

PyMuPDF is AGPL-3.0. 58 of the 136 papers are non-commercial, and 53 of those also forbid changed copies. Those papers and their figures stay under their own licences. See [Notice](NOTICE.md).
