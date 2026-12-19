"""Конфигурация запуска: пути, каналы, модели. Значения по умолчанию переопределяются из CLI/окружения."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODELS = {
    "bge": "BAAI/bge-large-en-v1.5",
    "qwen3_text": "Qwen/Qwen3-Embedding-4B",
    "colqwen25": "vidore/colqwen2.5-v0.2",
    "tomoro": "TomoroAI/tomoro-colqwen3-embed-4b",
    "colqwen35": "athrael-soju/colqwen3.5-4.5B-v3",
    "tomoro8b": "TomoroAI/tomoro-colqwen3-embed-8b",
    "qwen3vl": "Qwen/Qwen3-VL-Embedding-8B",
    "evie": "tencent/EVIE-4.5B",
    "evie8b": "tencent/EVIE-8B",
    "rerank": "Qwen/Qwen3-VL-Reranker-8B",
    "nemo_rr1b": "nvidia/Nemotron-3.5-Rerank-1B-BF16",
    "nemo_rr8b": "nvidia/Nemotron-3.5-Rerank-8B-BF16",
}
DEFAULT_CHANNELS = ("bm25", "bge", "qwen3_text", "colqwen25", "tomoro", "colqwen35", "tomoro8b", "qwen3vl",
                    "evie", "evie8b")
DEFAULT_RERANKERS = ("rerank",)


@dataclass
class Config:
    root: Path = Path(".")
    out: Path = Path("runs")
    channels: tuple[str, ...] = DEFAULT_CHANNELS
    rerank: bool = True
    rerank_k: int = 20
    rerankers: tuple[str, ...] = DEFAULT_RERANKERS  # первый — по умолчанию для поиска и отчёта
    vis_long_side: int = 1280  # страницы ~612x792 px — подтягиваем до 1280 по длинной стороне
    models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODELS))
    force: tuple[str, ...] = ()  # каналы, которые пересчитать, даже если есть кэш
    parallel_gpus: bool = True  # малые модели — по одной на GPU параллельно

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def scores_dir(self) -> Path:
        return self.out / "scores"

    @property
    def index_dir(self) -> Path:
        return self.out / "index"

    def model(self, name: str) -> str:
        return os.environ.get(f"MMRAG_MODEL_{name.upper()}", self.models[name])

    def prepare(self) -> Config:
        for path in (self.out, self.scores_dir, self.index_dir):
            path.mkdir(parents=True, exist_ok=True)
        return self
