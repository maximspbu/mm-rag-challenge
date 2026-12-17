"""Канал поиска: строит индекс страниц и оценивает все страницы документа для каждого вопроса."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from ..config import Config
from ..data import Corpus
from ..runtime import Timer, gpu_peak_mib, gpu_reset


class Channel(ABC):
    name: str = ""
    uses_gpu: bool = True
    big: bool = False  # 8B-модель: занимает все GPU (или квантуется)

    def __init__(self, cfg: Config, corpus: Corpus, gpu: int | None = None):
        self.cfg, self.corpus, self.gpu = cfg, corpus, gpu
        self.model = None
        self.device = "cpu"
        self.load_info: dict = {}
        self.index = None

    # --- реализуют наследники -------------------------------------------------------------------
    def load_model(self) -> None:
        """Загрузить модель в self.model (для CPU-каналов — ничего)."""
        return None

    @abstractmethod
    def build_index(self) -> None:
        """Посчитать представления всех страниц корпуса в self.index."""

    @abstractmethod
    def save_index(self, path: Path) -> None: ...

    @abstractmethod
    def load_index(self, path: Path) -> None: ...

    @abstractmethod
    def score(self, q: dict) -> np.ndarray:
        """Оценки всех страниц документа q["doc_id"] (длина = число страниц)."""

    index_suffix = ".npz"

    # --- общий цикл -------------------------------------------------------------------------------
    @property
    def model_id(self) -> str | None:
        return self.cfg.model(self.name) if self.name in self.cfg.models else None

    @property
    def index_path(self) -> Path:
        return self.cfg.index_dir / f"{self.name}{self.index_suffix}"

    def ensure_model(self) -> None:
        if self.model is None:
            self.load_model()

    def index_corpus(self) -> dict:
        """Строит и сохраняет индекс; возвращает замеры."""
        if self.uses_gpu:
            gpu_reset(self.gpu_scope)
        self.ensure_model()
        timer = Timer(self.gpu_scope)
        with timer.lap():
            self.build_index()
        self.save_index(self.index_path)
        return {"index_s": timer.total, "index_mib": self.index_path.stat().st_size / 2**20,
                "index_peak_vram_mib": gpu_peak_mib(self.gpu_scope) if self.uses_gpu else None}

    def search(self, questions: list[dict]) -> tuple[dict[str, np.ndarray], dict]:
        """Оценки для вопросов по одному (как при реальном поиске), с замером задержки на вопрос."""
        if self.index is None:
            self.load_index(self.index_path)
        self.ensure_model()
        timer = Timer(self.gpu_scope)
        scores = {}
        for q in questions:
            with timer.lap():
                scores[q["question_id"]] = np.asarray(self.score(q), dtype=np.float64)
        return scores, {"search_s": timer.total, "p95_ms": timer.p95_ms, "queries": len(questions),
                        "search_peak_vram_mib": gpu_peak_mib(self.gpu_scope) if self.uses_gpu else None}

    @property
    def gpu_scope(self):
        """Какие карты учитывать в замерах: свою или все (для 8B, разложенной по картам)."""
        return None if self.big else self.gpu

    def close(self) -> None:
        self.model = None
        self.index = None
        if self.uses_gpu:
            gpu_reset(self.gpu_scope)

    def run(self, questions: list[dict], reuse_index: bool = True) -> tuple[dict[str, np.ndarray], dict]:
        """Индекс (или готовый с диска) + поиск. Модель загружается один раз."""
        stats = {"model": self.model_id, "gpu": self.gpu}
        try:
            if reuse_index and self.index_path.exists():
                self.load_index(self.index_path)
                stats["index"] = "cached"
            else:
                stats.update(self.index_corpus())
            scores, s = self.search(questions)
            stats.update(s)
            stats["device"], stats["load"] = self.device, self.load_info
            peaks = [v for k, v in stats.items() if k.endswith("peak_vram_mib") and v is not None]
            stats["peak_vram_mib"] = max(peaks) if peaks else None
            return scores, stats
        finally:
            self.close()
