"""Settings, read from environment variables and ``.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ModelEndpoint(BaseModel):
    """An OpenAI-compatible chat endpoint."""

    base_url: str = "https://api.deepseek.com"
    api_key: SecretStr = SecretStr("")
    model: str = "deepseek-flash"
    structured_output: Literal["json_object", "json_schema"] = "json_object"
    temperature: float = 0.0
    max_output_tokens: int = 4096
    timeout_s: float = 120
    max_retries: int = 3
    extra_body: dict[str, Any] = {"thinking": {"type": "disabled"}}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MARI_", env_nested_delimiter="__", env_file=PROJECT_ROOT / ".env", extra="ignore"
    )

    llm: ModelEndpoint = ModelEndpoint()
    vlm: ModelEndpoint = ModelEndpoint()

    # Frozen names. The implementations load them through the interfaces in ``mari.interfaces``.
    text_embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    visual_embedding_model: str = "google/siglip-base-patch16-384"
    model_source: Literal["huggingface", "hf-mirror", "modelscope"] = "huggingface"
    model_device: Literal["auto", "cuda", "cpu"] = "auto"

    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'mari.db').as_posix()}"
    qdrant_url: str = "http://127.0.0.1:6333"
    neo4j_url: str = "bolt://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("")

    data_dir: Path = PROJECT_ROOT / "data"
    frontend_dir: Path = PROJECT_ROOT / "frontend" / "dist"
    config_dir: Path = PROJECT_ROOT / "configs"
    mcp_url: str = "http://127.0.0.1:8765/mcp"
    api_token: SecretStr = SecretStr("")
    published_locally: bool = Field(
        default=False, description="Set in docker-compose.yml: the port is published on this computer only."
    )
    tracing_url: str = Field(default="", description="Where to send traces, for example http://127.0.0.1:6006.")
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    mineru_command: str = "uvx --python 3.12 --from mineru==4.5.2 mineru-kit"
    mineru_tier: Literal["flash", "basic", "standard", "advanced"] = "flash"
    mineru_timeout_s: float = 1800

    @property
    def papers_dir(self) -> Path:
        return self.data_dir / "papers"

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"


@lru_cache
def get_settings() -> Settings:
    return Settings()
