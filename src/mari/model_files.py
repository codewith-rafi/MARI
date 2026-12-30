"""Download the local models once, from a source that works where the computer is, and find them again.

The files go to ``data/models``. Nothing is downloaded while a question is being answered.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .config import Settings, get_settings

#: The repositories also hold copies in other formats and pictures. They would double the download.
_UNUSED = ["onnx/*", "imgs/*", "assets/*", "*.jpg", "*.png", "*.onnx", "*.onnx_data"]
_ENDPOINTS = {"huggingface": "https://huggingface.co", "hf-mirror": "https://hf-mirror.com"}
_COMPLETE = "download-complete.txt"


def model_names(settings: Settings) -> list[str]:
    return [settings.text_embedding_model, settings.reranker_model, settings.visual_embedding_model]


def _directory(name: str, settings: Settings) -> Path:
    return settings.data_dir / "models" / name.replace("/", "--")


def is_downloaded(name: str, settings: Settings) -> bool:
    return (_directory(name, settings) / _COMPLETE).is_file()


def locate(name: str, settings: Settings | None = None) -> str:
    """The local folder of a downloaded model. Otherwise its name, which the libraries look up on Hugging Face."""
    settings = settings or get_settings()
    return str(_directory(name, settings).resolve()) if is_downloaded(name, settings) else name


def download(name: str, settings: Settings) -> Path:
    """Fetch one model. An interrupted download continues where it stopped."""
    target = _directory(name, settings)
    if is_downloaded(name, settings):
        return target
    target.mkdir(parents=True, exist_ok=True)
    source = settings.model_source
    if source == "modelscope":
        _from_modelscope(name, target)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(name, local_dir=target, endpoint=_ENDPOINTS[source], ignore_patterns=_UNUSED)
    if not (target / "config.json").is_file():
        raise OSError(f"{name}: the download from {source} is not a complete model")
    (target / _COMPLETE).write_text(f"{name} from {source}\n", encoding="utf-8")
    return target


def _from_modelscope(name: str, target: Path) -> None:
    """ModelScope's own tool runs in a separate environment, so it cannot change the versions used here."""
    uvx = shutil.which("uvx")
    if uvx is None:
        raise OSError("uvx was not found. Install uv first.")
    command = [uvx, "modelscope==1.40.3", "download", name, "--local-dir", str(target), "--exclude", *_UNUSED]
    if subprocess.run(command, env={**os.environ, "PYTHONUTF8": "1"}).returncode:
        raise OSError(f"ModelScope could not download {name}. Its message is above.")
