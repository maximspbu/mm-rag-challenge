"""Хранилище результатов каналов: оценки страниц по вопросам (runs/scores/<канал>.json) и замеры (runs/stats.json)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np


class ScoreStore:
    def __init__(self, scores_dir: Path, stats_path: Path):
        self.dir = scores_dir
        self.stats_path = stats_path
        self._lock = threading.Lock()
        self.stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}

    def path(self, name: str) -> Path:
        return self.dir / f"{name}.json"

    def has(self, name: str, question_ids=None) -> bool:
        if not self.path(name).exists():
            return False
        if question_ids is None:
            return True
        return set(question_ids) <= set(self.load(name))

    def save(self, name: str, scores: dict[str, np.ndarray], stats: dict | None = None) -> None:
        with self._lock:
            old = self.load(name) if self.path(name).exists() else {}
            old.update(scores)
            self.path(name).write_text(json.dumps({k: [float(x) for x in v] for k, v in old.items()}))
            if stats is not None:
                self.stats[name] = stats
                self.stats_path.write_text(json.dumps(self.stats, indent=2, ensure_ascii=False))
                print(name, json.dumps(stats, ensure_ascii=False), flush=True)

    def put_stat(self, key: str, value) -> None:
        with self._lock:
            self.stats[key] = value
            self.stats_path.write_text(json.dumps(self.stats, indent=2, ensure_ascii=False))

    def load(self, name: str) -> dict[str, np.ndarray]:
        raw = json.loads(self.path(name).read_text())
        return {k: np.array(v, dtype=np.float64) for k, v in raw.items()}

    def load_many(self, names) -> dict[str, dict[str, np.ndarray]]:
        return {n: self.load(n) for n in names if self.path(n).exists()}
