"""Метрики (как в evaluate.py курса) и сводка по категориям."""

from __future__ import annotations

import math
from collections import defaultdict

CATEGORIES = ("text", "table", "visual", "multi")


def question_metrics(relevant, ranked) -> dict[str, float]:
    gold = set(relevant)
    ranks = [r for r, page in enumerate(ranked[:5], 1) if page in gold]
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(5, len(gold)) + 1))
    return {
        "recall@5": len(ranks) / len(gold),
        "ndcg@5": sum(1 / math.log2(r + 1) for r in ranks) / ideal,
        "mrr@5": 1 / ranks[0] if ranks else 0.0,
        "all_evidence@5": float(len(ranks) == len(gold)),
    }


def evaluate(questions: list[dict], ranked: dict[str, list[int]]) -> dict[str, dict[str, float]]:
    groups = defaultdict(list)
    for q in questions:
        m = question_metrics(q["relevant"], ranked[q["question_id"]])
        groups["all"].append(m)
        groups[q.get("category", "?")].append(m)
    return {g: {k: sum(m[k] for m in ms) / len(ms) for k in ms[0]} | {"count": len(ms)} for g, ms in groups.items()}


def objective(result: dict) -> float:
    """Цель подбора: Recall@5 (основная метрика) + небольшой вес nDCG@5 (тай-брейк лидерборда)."""
    return result["all"]["recall@5"] + 0.25 * result["all"]["ndcg@5"]
