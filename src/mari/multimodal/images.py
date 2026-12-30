"""Preparing figure crops for the two models that look at them."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from PIL import Image

#: DeepSeek scales an image down to about this many pixels before the model sees it (docs read 2026-12-25).
MODEL_PIXELS = 1300 * 1300
MAX_TILES = 4
_OVERLAP = 0.08
# A 300 dpi crop of a full A3 page is about 17 million pixels. Anything far above that is a broken file.
Image.MAX_IMAGE_PIXELS = 120_000_000


def load_rgb(path: Path) -> Image.Image:
    """Open an image on a white background: transparent areas would otherwise turn black."""
    with Image.open(path) as image:
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            image = image.convert("RGBA")
            white = Image.new("RGBA", image.size, "white")
            return Image.alpha_composite(white, image).convert("RGB")
        return image.convert("RGB")


def tile_grid(width: int, height: int) -> tuple[int, int]:
    """Columns and rows needed so that small print survives the model's own downscaling. (1, 1) means no tiles."""
    if width * height <= MODEL_PIXELS * 1.3:
        return 1, 1
    wanted = min(MAX_TILES, math.ceil(width * height / MODEL_PIXELS))
    grids = [(c, r) for c in range(1, wanted + 1) for r in range(1, wanted + 1) if 2 <= c * r <= wanted]
    # Prefer the grid whose tiles are closest to square, then the one with more tiles.
    return min(grids, key=lambda g: (abs(math.log((width / g[0]) / (height / g[1]))), -g[0] * g[1]))


def upright(path: Path, turned: int, cache: Path) -> Path:
    """A copy in which text that is turned clockwise by ``turned`` degrees can be read normally."""
    if turned == 0:
        return path
    target = cache / f"{hashlib.sha256(path.read_bytes()).hexdigest()[:16]}-turned{turned}.png"
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        load_rgb(path).rotate(turned, expand=True).save(target)  # Pillow rotates anticlockwise
    return target


def views(path: Path, cache: Path) -> list[Path]:
    """The whole image, followed by enlarged parts in reading order when the image is too large to read at once."""
    image = load_rgb(path)
    columns, rows = tile_grid(*image.size)
    if (columns, rows) == (1, 1):
        return [path]
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    paths = [path]
    width, height = image.width / columns, image.height / rows
    for row in range(rows):
        for column in range(columns):
            target = cache / f"{key}-{columns}x{rows}-r{row}c{column}.png"
            if not target.exists():
                box = (
                    max(0, round((column - _OVERLAP) * width)),
                    max(0, round((row - _OVERLAP) * height)),
                    min(image.width, round((column + 1 + _OVERLAP) * width)),
                    min(image.height, round((row + 1 + _OVERLAP) * height)),
                )
                image.crop(box).save(target)
            paths.append(target)
    return paths
