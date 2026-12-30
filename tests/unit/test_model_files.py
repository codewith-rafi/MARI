from __future__ import annotations

import huggingface_hub
import pytest

from mari import model_files
from mari.config import Settings


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path, model_source="hf-mirror")


def test_a_model_is_used_locally_only_after_a_complete_download(settings, monkeypatch):
    calls = []

    def fetch(name, local_dir, endpoint, ignore_patterns):
        calls.append(endpoint)
        if len(calls) == 1:
            raise OSError("connection lost")
        (local_dir / "config.json").write_text("{}")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    with pytest.raises(OSError, match="connection lost"):
        model_files.download("a/b", settings)
    assert model_files.locate("a/b", settings) == "a/b"
    target = model_files.download("a/b", settings)
    assert model_files.locate("a/b", settings) == str(target.resolve())
    model_files.download("a/b", settings)
    assert calls == ["https://hf-mirror.com"] * 2


def test_a_download_without_a_model_is_refused(settings, monkeypatch):
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: None)
    with pytest.raises(OSError, match="not a complete model"):
        model_files.download("a/b", settings)
