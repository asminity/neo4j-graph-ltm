import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values


class ConfigurationError(ValueError):
    pass


def _load_env(path: Path) -> dict[str, str | None]:
    return {**dotenv_values(path, interpolate=False), **os.environ}


@dataclass(frozen=True)
class ModelConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)

    @classmethod
    def load(cls, path: Path = Path(".env"), *, prefix: str = "OPENAI"):
        values = _load_env(path)
        suffixes = ("BASE_URL", "MODEL", "API_KEY")
        if not any(values.get(f"{prefix}_{suffix}") for suffix in suffixes):
            prefix = "OPENAI"

        for suffix in suffixes:
            key = f"{prefix}_{suffix}"
            if not values.get(key):
                raise ConfigurationError(f"Set {key} in {path} or the environment")
        return cls(
            base_url=values[f"{prefix}_BASE_URL"],
            model=values[f"{prefix}_MODEL"],
            api_key=values[f"{prefix}_API_KEY"],
        )


@dataclass(frozen=True)
class EmbeddingConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    dimensions: int = 1536

    @classmethod
    def load(cls, path: Path = Path(".env")):
        values = _load_env(path)
        model = values.get("OPENAI_EMBEDDING_MODEL")
        if not model:
            raise ConfigurationError(f"Set OPENAI_EMBEDDING_MODEL in {path} or the environment")

        base_url = values.get("OPENAI_EMBEDDING_BASE_URL") or values.get("OPENAI_BASE_URL")
        api_key = values.get("OPENAI_EMBEDDING_API_KEY") or values.get("OPENAI_API_KEY")
        if not base_url:
            raise ConfigurationError(f"Set OPENAI_EMBEDDING_BASE_URL in {path} or the environment")
        if not api_key:
            raise ConfigurationError(f"Set OPENAI_EMBEDDING_API_KEY in {path} or the environment")

        dimensions_key = (
            "OPENAI_EMBEDDING_DIMENSIONS"
            if values.get("OPENAI_EMBEDDING_DIMENSIONS")
            else "EMBEDDING_DIMENSIONS"
        )
        raw_dims = values.get(dimensions_key)
        try:
            dimensions = int(raw_dims) if raw_dims else 1536
        except ValueError as exc:
            raise ConfigurationError(f"{dimensions_key} must be a positive integer") from exc
        if dimensions <= 0:
            raise ConfigurationError(f"{dimensions_key} must be a positive integer")

        return cls(
            base_url=base_url,
            model=model,
            api_key=api_key,
            dimensions=dimensions,
        )


@dataclass(frozen=True)
class MemoryConfig:
    uri: str
    user: str
    password: str = field(repr=False)
    database: str | None = None

    @classmethod
    def load(cls, path: Path = Path(".env")):
        values = _load_env(path)
        for key in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
            if not values.get(key):
                raise ConfigurationError(f"Set {key} in {path} or the environment")

        return cls(
            values["NEO4J_URI"],
            values["NEO4J_USER"],
            values["NEO4J_PASSWORD"],
            values.get("NEO4J_DATABASE") or None,
        )
