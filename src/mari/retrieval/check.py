"""Check that BGE-M3 and the reranker work on this computer: ``uv run python -m mari.retrieval.check``.

Needs no database and no API key. The first run downloads the models, about 2.3 GB each.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import typer

from ..config import get_settings
from ..runtime import run
from .models import BgeM3Embedder, BgeReranker

app = typer.Typer(add_completion=False)
_TOOL_TIMEOUT_S = 45  # Budget.tool_timeout_s in contracts/experiment.py

PASSAGES = [
    "The network was fitted to 227,835 chest radiograph studies with free-text reports from a Boston hospital.",
    "Compared with radiologists, the system missed small lung nodules more often.",
    "Fundus photographs were graded for diabetic retinopathy by two ophthalmologists.",
    "The code is written in Python and runs on a single graphics card.",
]
#: Questions that share few words with the right passage, so matching words alone is not enough.
QUESTIONS = [
    ("What data was the X-ray model trained on?", 0),
    ("What are the weaknesses of the AI at finding pulmonary lesions?", 1),
    ("Who labelled the eye images?", 2),
]


def _best(scores: Sequence[float]) -> int:
    return max(range(len(scores)), key=scores.__getitem__)


async def check(embedder: BgeM3Embedder, reranker: BgeReranker, rerank_passages: int = 50) -> bool:
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    typer.echo(f"PyTorch {torch.__version__}, graphics card: {gpu or 'not used'}")
    ok = True

    typer.echo(f"\nLoading {embedder.name} ...")
    started = time.perf_counter()
    vectors = await embedder.embed_documents(PASSAGES)
    typer.echo(f"  ready after {time.perf_counter() - started:.0f} s")
    if len(vectors[0]) != embedder.dimension:
        typer.echo(f"  FAILED: vectors have {len(vectors[0])} numbers instead of {embedder.dimension}. Wrong model?")
        return False
    right = 0
    for question, answer in QUESTIONS:
        query = await embedder.embed_query(question)
        right += _best([sum(a * b for a, b in zip(query, vector, strict=True)) for vector in vectors]) == answer
    ok &= right == len(QUESTIONS)
    typer.echo(f"  {'ok' if right == len(QUESTIONS) else 'FAILED'}: found the right passage for {right} of 3 questions")
    long = " ".join(PASSAGES * 5)  # about as long as a real passage
    started = time.perf_counter()
    await embedder.embed_documents([long] * 32)
    typer.echo(f"  speed: {32 / (time.perf_counter() - started):.1f} passages per second")

    typer.echo(f"\nLoading {reranker.name} ...")
    started = time.perf_counter()
    await reranker.score("warm-up", PASSAGES[:1])
    typer.echo(f"  ready after {time.perf_counter() - started:.0f} s")
    right = 0
    for question, answer in QUESTIONS:
        right += _best(await reranker.score(question, PASSAGES)) == answer
    ok &= right == len(QUESTIONS)
    typer.echo(f"  {'ok' if right == len(QUESTIONS) else 'FAILED'}: ranked the right passage first for {right} of 3")
    started = time.perf_counter()
    await reranker.score(QUESTIONS[0][0], [long] * rerank_passages)
    seconds = time.perf_counter() - started
    typer.echo(f"  speed: {seconds:.1f} s to rerank {rerank_passages} passages, as in one search")
    if seconds > _TOOL_TIMEOUT_S / 2:
        ok = False
        typer.echo(f"  TOO SLOW: a search is stopped after {_TOOL_TIMEOUT_S} s. Use the graphics card if there is one.")
    if gpu:
        typer.echo(f"\nGraphics memory used at most: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    return ok


@app.command()
def main() -> None:
    """Load both models, ask three questions and measure the speed."""
    settings = get_settings()
    embedder = BgeM3Embedder(settings.text_embedding_model, settings.model_device)
    reranker = BgeReranker(settings.reranker_model, settings.model_device)
    try:
        ok = run(check(embedder, reranker))
    except (OSError, ConnectionError) as error:
        typer.echo(f"\nA model could not be loaded: {str(error).splitlines()[0]}", err=True)
        typer.echo("Check the internet connection and the download source, then run this again.", err=True)
        raise typer.Exit(1) from None
    typer.echo("\nEverything works." if ok else "\nSomething is wrong. Send this whole output to Claude.")
    raise typer.Exit(0 if ok else 1)


if __name__ == "__main__":
    app()
