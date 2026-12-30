"""A quick test that the image-text model is the right one and works on this computer."""

from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image

from .embedder import SiglipEmbedder

_COLOURS = {"red": (220, 30, 30), "green": (30, 170, 60), "blue": (30, 60, 220)}


async def colours_matched(embedder: SiglipEmbedder) -> int:
    """How many of three plain pictures the model matches to the name of their colour."""
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for name, colour in _COLOURS.items():
            path = Path(folder) / f"{name}.png"
            Image.new("RGB", (384, 384), colour).save(path)
            paths.append(path)
        images = await embedder.embed_images(paths)
    right = 0
    for number, name in enumerate(_COLOURS):
        query = await embedder.embed_query(f"a plain {name} picture")
        scores = [sum(a * b for a, b in zip(query, image, strict=True)) for image in images]
        right += scores.index(max(scores)) == number
    return right
