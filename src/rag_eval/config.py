"""Run settings and models (committed), and machine-specific paths (not committed)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Model(Strict):
    label: str
    role: Literal["embedder", "reranker", "rewriter"]
    binary: str
    file: str
    port: int
    args: list[str]
    source: str = ""  # where to download the file


class Settings(Strict):
    gpu_idle_limit_mib: int


class Config(Strict):
    settings: Settings
    models: dict[str, Model]

    def by_role(self, role: str) -> Model:
        found = [m for m in self.models.values() if m.role == role]
        if len(found) != 1:
            raise ValueError(f"exactly one {role} is required")
        return found[0]


def load_config(path: Path) -> Config:
    return Config(**tomllib.loads(path.read_text()))


class Paths:
    """Expands {name} placeholders from the local paths file."""

    def __init__(self, path: Path):
        if not path.exists():
            raise SystemExit(f"{path} not found. Copy config/paths.example.toml and edit it.")
        self.values = {k: str(Path(v).expanduser()) for k, v in tomllib.loads(path.read_text()).items()}

    def expand(self, text: str) -> str:
        return text.format_map(self.values) if "{" in text and not text.startswith('{"') else text


def server_command(model: Model, expand=lambda text: text) -> list[str]:
    return [
        expand(model.binary), "--host", "127.0.0.1", "--port", str(model.port), "-m", expand(model.file),
        "-ngl", "99", "--fit", "off", "--no-webui", *[expand(a) for a in model.args],
    ]
