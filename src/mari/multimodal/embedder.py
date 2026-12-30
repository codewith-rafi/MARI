"""The image-text model: figures and questions as vectors in one space.

SigLIP expects text padded to exactly 64 tokens, and SigLIP 2 also expects lower case. Both are easy to miss and quietly
ruin retrieval, so they are fixed here instead of being left to the tokenizer's defaults.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import Settings
from ..model_files import locate
from .images import load_rgb

_TEXT_LENGTH = 64


def pick_device(preference: str = "auto") -> str:
    import torch

    if preference == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "MARI_MODEL_DEVICE is 'cuda', but this PyTorch build cannot use the GPU. "
            "Install the CUDA build of PyTorch, or set MARI_MODEL_DEVICE=cpu."
        )
    return preference


class SiglipEmbedder:
    """Implements ``VisualEmbedder``. The model is loaded on first use, in a worker thread."""

    def __init__(self, model: str, device: str = "auto", batch_size: int = 8, dimension: int = 768) -> None:
        self.name = model
        self.dimension = dimension
        self._device_preference = device
        self._batch_size = batch_size
        self._loaded: tuple[Any, Any, Any, str] | None = None
        # One lock for loading and running: two forward passes at once would only compete for the same memory.
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> SiglipEmbedder:
        return cls(settings.visual_embedding_model, settings.model_device)

    async def embed_images(self, paths: Sequence[Path]) -> list[list[float]]:
        return await asyncio.to_thread(self._images, list(paths))

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_queries([text]))[0]

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._texts, list(texts))

    def _load(self) -> tuple[Any, Any, Any, str]:
        if self._loaded is None:
            import torch
            from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

            source = locate(self.name)
            device = pick_device(self._device_preference)
            dtype = torch.float16 if device == "cuda" else torch.float32
            model = AutoModel.from_pretrained(source, dtype=dtype).to(device).eval()
            size = model.config.vision_config.hidden_size
            if size != self.dimension:
                raise ValueError(f"{self.name} produces {size} numbers per image, not {self.dimension}")
            # The PIL backend gives the same pixels on every computer and does not need torchvision.
            processor = AutoImageProcessor.from_pretrained(source, backend="pil")
            self._loaded = (model, processor, AutoTokenizer.from_pretrained(source), device)
        return self._loaded

    def _images(self, paths: list[Path]) -> list[list[float]]:
        import torch

        vectors: list[list[float]] = []
        with self._lock, torch.inference_mode():
            model, processor, _, device = self._load()
            for start in range(0, len(paths), self._batch_size):
                images = [load_rgb(path) for path in paths[start : start + self._batch_size]]
                pixels = processor(images=images, return_tensors="pt")["pixel_values"]
                vectors += _normalised(model.get_image_features(pixel_values=pixels.to(device, model.dtype)))
        return vectors

    def _texts(self, texts: list[str]) -> list[list[float]]:
        import torch

        vectors: list[list[float]] = []
        with self._lock, torch.inference_mode():
            model, _, tokenizer, device = self._load()
            for start in range(0, len(texts), 32):
                tokens = tokenizer(
                    [text.lower() for text in texts[start : start + 32]],
                    padding="max_length",
                    truncation=True,
                    max_length=_TEXT_LENGTH,
                    return_tensors="pt",
                )
                vectors += _normalised(model.get_text_features(input_ids=tokens["input_ids"].to(device)))
        return vectors


def _normalised(output: Any) -> list[list[float]]:
    import torch

    features = output if isinstance(output, torch.Tensor) else output.pooler_output
    return torch.nn.functional.normalize(features.float(), dim=-1).cpu().tolist()
