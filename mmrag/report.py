"""Таблицы для REPORT.md: конфигурации на dev по категориям, ресурсы, ошибки финальной конфигурации."""

from __future__ import annotations

from .evaluation import CATEGORIES, evaluate
from .pipeline import Pipeline
from .tuning import default_config


def experiment_configs(available: list[str], has_rr: bool, final: dict) -> dict[str, dict]:
    struct = {"pos": 2.0, "ref": 1.0}
    out = {}
    single = lambda ch: {"w": {ch: 1.0}}  # noqa: E731
    for ch in ("bge", "bm25", "qwen3_text", "colqwen25", "tomoro", "colqwen35", "qwen3vl"):
        if ch in available:
            out[f"только {ch}" + (" (baseline)" if ch == "bge" else "")] = single(ch)
    if {"bm25", "bge"} <= set(available):
        out["BM25 + BGE"] = {"w": {"bm25": 1.0, "bge": 1.0}}
    text = [c for c in ("bm25", "qwen3_text") if c in available]
    vis = [c for c in ("colqwen25", "tomoro", "colqwen35", "qwen3vl") if c in available]
    if text:
        out["текст: " + " + ".join(text)] = {"w": {c: 1.0 for c in text}}
    if vis:
        out["картинки: " + " + ".join(vis)] = {"w": {c: 1.0 for c in vis}}
    if text and vis:
        out["текст + картинки"] = {"w": {c: 1.0 for c in text + vis}}
        out["текст + картинки + структура"] = {"w": {c: 1.0 for c in text + vis}, **struct}
        if has_rr:
            out["… + reranker"] = default_config(text + vis, rerank=True)
    out[f"ФИНАЛ: {final['name']}"] = final["cfg"]
    return out


def build(pipe: Pipeline) -> str:
    dev = pipe.corpus.split("dev")
    fuser = pipe.fuser()
    final = pipe.load_config()
    lines = ["## Конфигурации на dev", "",
             "| Конфигурация | Recall@5 | nDCG@5 | MRR@5 | AllEvidence@5 | " + " | ".join(CATEGORIES) + " |",
             "|---|---:|---:|---:|---:|" + "---:|" * len(CATEGORIES)]
    for name, cfg in experiment_configs(fuser.channels, fuser.rerank is not None, final).items():
        r = evaluate(dev, fuser.rank(dev, cfg))
        a = r["all"]
        lines.append(f"| {name} | {a['recall@5']:.4f} | {a['ndcg@5']:.4f} | {a['mrr@5']:.4f} | "
                     f"{a['all_evidence@5']:.4f} | " + " | ".join(f"{r[c]['recall@5']:.3f}" for c in CATEGORIES if c in r) + " |")
    lines += ["", "Выбор финала (подобранные веса — leave-one-document-out):", ""]
    lines += [f"- {n}: R@5 {v['recall@5']:.4f}, nDCG@5 {v['ndcg@5']:.4f}" for n, v in final["selection"].items()]
    lines += ["", "## Ресурсы", "",
              "| Канал | Модель | Устройство | Индекс, МиБ | Индексация, с | Поиск, с (вопросов) | P95, мс | Пик VRAM, МиБ |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for name, st in pipe.store.stats.items():
        if isinstance(st, dict) and "search_s" in st:
            lines.append(f"| {name} | {st.get('model') or '—'} | {st.get('device', '—')} | {st.get('index_mib', 0):.1f} | "
                         f"{st.get('index_s', 0):.1f} | {st['search_s']:.1f} ({st.get('queries', '?')}) | "
                         f"{st.get('p95_ms') or 0:.1f} | {st.get('peak_vram_mib') or 0:.0f} |")
    lines += ["", "## Ошибки финальной конфигурации на dev", "",
              "| Вопрос | Категория | Разметка | Выдача | Текст вопроса |", "|---|---|---|---|---|"]
    ranked = fuser.rank(dev, final["cfg"])
    for q in dev:
        got = ranked[q["question_id"]]
        if not set(q["relevant"]) <= set(got):
            lines.append(f"| {q['question_id']} | {q['category']} | {q['relevant']} | {got} | {q['question'][:100]} |")
    text = "\n".join(lines) + "\n"
    (pipe.cfg.out / "report_tables.md").write_text(text)
    return text
