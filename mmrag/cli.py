"""Командная строка.

    python -m mmrag run                  # всё: индексы → поиск dev+test → reranker → выбор конфигурации → runs/test.jsonl
    python -m mmrag index                # только индексы страниц (runs/index/)
    python -m mmrag search --split test  # обработка запросов по готовым индексам и runs/config.json
    python -m mmrag tune                 # заново выбрать конфигурацию по оценкам из runs/scores/
    python -m mmrag report               # таблицы для отчёта → runs/report_tables.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_CHANNELS, DEFAULT_RERANKERS, Config


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="mmrag", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "index", "search", "tune", "report"])
    ap.add_argument("--root", type=Path, default=Path("."), help="корень с папкой data/")
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--channels", default=",".join(DEFAULT_CHANNELS))
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--rerank-k", type=int, default=20)
    ap.add_argument("--rerankers", default=",".join(DEFAULT_RERANKERS),
                    help="reranker'ы через запятую: rerank (Qwen3-VL-8B), nemo_rr1b, nemo_rr8b")
    ap.add_argument("--force", default="", help="каналы через запятую, которые пересчитать")
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--recompute", action="store_true", help="search: заново закодировать вопросы (замер задержки)")
    ap.add_argument("--no-parallel", action="store_true", help="не распределять малые модели по нескольким GPU")
    a = ap.parse_args(argv)

    cfg = Config(root=a.root, out=a.root / a.out if not a.out.is_absolute() else a.out,
                 channels=tuple(c for c in a.channels.split(",") if c), rerank=not a.no_rerank,
                 rerank_k=a.rerank_k, rerankers=tuple(r for r in a.rerankers.split(",") if r), force=tuple(c for c in a.force.split(",") if c),
                 parallel_gpus=not a.no_parallel)
    from .pipeline import Pipeline

    pipe = Pipeline(cfg)
    if a.command == "run":
        pipe.run_all()
        from .report import build

        print(build(pipe))
    elif a.command == "index":
        pipe.run_channels(pipe.corpus.questions, index_only=True)
    elif a.command == "search":
        pipe.search(a.split, recompute=a.recompute)
    elif a.command == "tune":
        chosen = pipe.select()
        pipe.predict("dev", chosen["cfg"])
        pipe.predict("test", chosen["cfg"])
    elif a.command == "report":
        from .report import build

        print(build(pipe))


if __name__ == "__main__":
    main()
