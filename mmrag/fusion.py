"""Слияние каналов: z-нормировка внутри документа, взвешенная сумма, признаки структуры, reranking.

Конфигурация слияния — словарь (сохраняется в runs/config.json)::

    {"w": {"bm25": 1.0, "tomoro": 2.0, ...},  # веса каналов
     "pos": 2.0,  # бонус явно упомянутым страницам
     "ref": 1.0,  # бонус страницам, где встречается «Figure/Table N»
     "cap": 0.0,  # бонус страницам с настоящей подписью «Figure N:» (а не упоминанием в тексте)
     "sec": 0.0,  # бонус страницам с заголовком «Unit/Chapter/Section N» из вопроса
     "cut": 0.0,  # штраф страницам вне «first N pages»
     "meth": 0.0,  # бонус странице методологии для вопросов «how many <людей>» в опросах
     "nb": 0.0,   # доля оценки лучшего соседа (многостраничные ответы часто идут подряд)
     "rr": 2.0,   # вес reranker'а внутри top-K
     "rr_model": "rerank",  # чей reranker: rerank (Qwen3-VL-8B), nemo_rr1b, nemo_rr8b
     "rr_top5": False}  # reranker только переставляет top-5 первой стадии (состав и Recall@5 не меняются)
"""

from __future__ import annotations

import numpy as np


def zscore(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-9 else np.zeros_like(x)


def rank_pages(scores: np.ndarray, k: int = 5) -> list[int]:
    """Top-k страниц; при равенстве выше страница с меньшим номером."""
    return [int(i) for i in np.lexsort((np.arange(len(scores)), -scores))[:k]]


class Fuser:
    """Хранит z-оценки всех каналов и признаки структуры; считает итоговые оценки для конфигурации."""

    def __init__(self, channel_scores: dict[str, dict[str, np.ndarray]], features, rerank_scores=None):
        self.z = {ch: {qid: zscore(v) for qid, v in sc.items()} for ch, sc in channel_scores.items()}
        self.features = features
        self.rerank = rerank_scores

    @property
    def channels(self) -> list[str]:
        return list(self.z)

    def first_stage(self, q: dict, cfg: dict) -> np.ndarray:
        qid = q["question_id"]
        s = None
        for ch, w in cfg["w"].items():
            if w and ch in self.z and qid in self.z[ch]:
                s = w * self.z[ch][qid] if s is None else s + w * self.z[ch][qid]
        if s is None:
            raise ValueError(f"{qid}: нет ни одного канала из {list(cfg['w'])}")
        f = self.features(q)
        for key in ("pos", "ref", "cap", "sec", "meth"):
            if cfg.get(key):
                s = s + cfg[key] * f[key]
        if cfg.get("cut"):
            s = s - cfg["cut"] * f["out"]
        if cfg.get("nb"):
            neighbour = np.maximum(np.r_[s[1:], -np.inf], np.r_[-np.inf, s[:-1]])
            s = s + cfg["nb"] * np.maximum(neighbour, s.min())
        return s

    def final(self, q: dict, cfg: dict) -> np.ndarray:
        s = self.first_stage(q, cfg)
        rr = self.rerank.get(q["question_id"]) if self.rerank is not None and cfg.get("rr") else None
        if rr is None:
            return s
        if cfg.get("rr_top5"):
            return reorder_top(s, rr, cfg["rr"], 5)
        return apply_rerank(s, rr, cfg.get("rr", 0.0))

    def rank(self, questions: list[dict], cfg: dict, k: int = 5) -> dict[str, list[int]]:
        return {q["question_id"]: rank_pages(self.final(q, cfg), k) for q in questions}


def apply_rerank(first: np.ndarray, rr: np.ndarray, w_rr: float) -> np.ndarray:
    """rr — оценки reranker'а для кандидатов (NaN у остальных). Кандидаты остаются выше остальных страниц,
    внутри них порядок = z(первая стадия) + w_rr · z(reranker)."""
    cand = np.flatnonzero(np.isfinite(rr))
    if not len(cand) or not w_rr:
        return first
    out = first.copy()
    out[cand] = 1e6 + zscore(first[cand]) + w_rr * zscore(rr[cand])
    return out


def reorder_top(first: np.ndarray, rr: np.ndarray, w_rr: float, k: int = 5) -> np.ndarray:
    """Состав top-k берётся из первой стадии, порядок внутри — z(первая стадия) + w_rr · z(reranker).
    Страницы top-k без оценки reranker'а получают минимальную оценку reranker'а среди top-k."""
    top = np.array(rank_pages(first, k))
    r = rr[top].astype(np.float64)
    if not np.isfinite(r).any() or not w_rr:
        return first
    r[~np.isfinite(r)] = np.nanmin(r)
    out = first.copy()
    out[top] = 1e6 + zscore(first[top]) + w_rr * zscore(r)
    return out
