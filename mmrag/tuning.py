"""Подбор конфигурации слияния на dev: покоординатный подъём по сетке значений.

dev маленький (40 вопросов, 7 документов), поэтому обобщение проверяется leave-one-document-out:
веса подбираются на 6 документах и оцениваются на седьмом.
"""

from __future__ import annotations

import copy

from .evaluation import evaluate, objective
from .fusion import Fuser

GRID = {"w": [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0], "pos": [0.0, 1.0, 2.0, 4.0], "ref": [0.0, 0.5, 1.0, 2.0],
        "nb": [0.0, 0.15, 0.3], "cap": [0.0, 0.5, 1.0, 2.0],
        "sec": [0.0, 0.5, 1.0, 2.0], "cut": [0.0, 1.0, 4.0], "meth": [0.0, 1.0, 2.0, 4.0], "rr": [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]}


def default_config(channels, rerank: bool = False) -> dict:
    return {"w": {c: 1.0 for c in channels}, "pos": 2.0, "ref": 1.0, "nb": 0.0, "rr": 2.0 if rerank else 0.0}


def score(fuser: Fuser, questions, cfg) -> float:
    return objective(evaluate(questions, fuser.rank(questions, cfg)))


def coordinate_ascent(fuser: Fuser, questions, channels, rerank: bool = False, start=None, rounds: int = 3) -> dict:
    cfg = copy.deepcopy(start) if start else default_config(channels, rerank)
    best = score(fuser, questions, cfg)
    keys = [("w", c) for c in channels] + [("pos",), ("ref",), ("cap",), ("sec",), ("cut",), ("meth",), ("nb",)] + ([("rr",)] if rerank else [])
    for _ in range(rounds):
        improved = False
        for key in keys:
            for value in GRID[key[0]]:
                cand = copy.deepcopy(cfg)
                if key[0] == "w":
                    cand["w"][key[1]] = value
                    if not any(cand["w"].values()):
                        continue
                else:
                    cand[key[0]] = value
                val = score(fuser, questions, cand)
                if val > best + 1e-9:
                    best, cfg, improved = val, cand, True
        if not improved:
            break
    return cfg


def leave_one_doc_out(fuser: Fuser, questions, channels, rerank: bool = False) -> dict:
    ranked = {}
    for doc in sorted({q["doc_id"] for q in questions}):
        train = [q for q in questions if q["doc_id"] != doc]
        held = [q for q in questions if q["doc_id"] == doc]
        cfg = coordinate_ascent(fuser, train, channels, rerank) if train else default_config(channels, rerank)
        ranked.update(fuser.rank(held, cfg))
    return evaluate(questions, ranked)
