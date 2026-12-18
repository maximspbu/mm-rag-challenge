"""Оркестрация: каналы (параллельно по GPU) → слияние → reranking → выбор конфигурации → предсказания."""

from __future__ import annotations

import json
import threading
import traceback

from course.challenge import page_catalog, validate, write_jsonl

from .channels import REGISTRY
from .config import Config
from .data import Corpus
from .evaluation import evaluate, objective
from .features import StructureFeatures
from .fusion import Fuser, rank_pages
from .rerank import Reranker
from .runtime import n_gpus
from .store import ScoreStore
from .tuning import coordinate_ascent, default_config, leave_one_doc_out


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg.prepare()
        self.corpus = Corpus.load(cfg.data)
        self.features = StructureFeatures(self.corpus)
        self.store = ScoreStore(cfg.scores_dir, cfg.out / "stats.json")

    # --- первая стадия ---------------------------------------------------------------------------
    def _run_channel(self, name: str, gpu, questions, index_only: bool, reuse_index: bool) -> None:
        channel = REGISTRY[name](self.cfg, self.corpus, gpu)
        try:
            if index_only:
                stats = {"model": channel.model_id, "gpu": gpu, **channel.index_corpus()}
                self.store.put_stat(f"{name}_index", stats)
                print(name, json.dumps(stats), flush=True)
            else:
                scores, stats = channel.run(questions, reuse_index=reuse_index)
                self.store.save(name, scores, stats)
        except Exception as exc:  # noqa: BLE001 — один упавший канал не должен ронять весь прогон
            traceback.print_exc()
            print(f"!!! канал {name} пропущен: {exc}", flush=True)
        finally:
            channel.close()

    def run_channels(self, questions, index_only=False, reuse_index=True, recompute=False) -> None:
        qids = [q["question_id"] for q in questions]
        todo = [c for c in self.cfg.channels
                if recompute or c in self.cfg.force or index_only or not self.store.has(c, qids)]
        run = lambda name, gpu: self._run_channel(name, gpu, questions, index_only,  # noqa: E731
                                                  reuse_index and name not in self.cfg.force)
        for name in [c for c in todo if not REGISTRY[c].uses_gpu]:
            run(name, None)
        small = [c for c in todo if REGISTRY[c].uses_gpu and not REGISTRY[c].big]
        big = [c for c in todo if REGISTRY[c].big]
        if self.cfg.parallel_gpus and n_gpus() >= 2 and len(small) > 1:
            queues = [small[i :: n_gpus()] for i in range(n_gpus())]
            print("параллельно по GPU:", queues, flush=True)
            threads = [threading.Thread(target=lambda names, g: [run(c, g) for c in names], args=(names, g))
                       for g, names in enumerate(queues) if names]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        else:
            for name in small:
                run(name, 0 if n_gpus() else None)
        for name in big:
            run(name, None)

    def fuser(self, with_rerank: bool = True) -> Fuser:
        scores = self.store.load_many(self.cfg.channels)
        rerank = self.store.load("rerank") if with_rerank and self.store.has("rerank") else None
        return Fuser(scores, self.features, rerank)

    # --- вторая стадия ---------------------------------------------------------------------------
    def run_rerank(self, questions, first_cfg: dict, recompute: bool = False) -> None:
        qids = [q["question_id"] for q in questions]
        same_first = self.store.stats.get("rerank", {}).get("first_stage_cfg") == first_cfg
        if not recompute and same_first and self.store.has("rerank", qids):
            return
        reranker = Reranker(self.cfg, self.corpus)
        try:
            scores, stats = reranker.run(questions, self.fuser(with_rerank=False), first_cfg)
            self.store.save("rerank", scores, stats)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            print(f"!!! reranker пропущен: {exc}", flush=True)
        finally:
            reranker.close()

    # --- выбор конфигурации ----------------------------------------------------------------------
    def select(self) -> dict:
        """Кандидаты: равные веса / подобранные веса, без reranker'а / с ним. Подобранные оцениваются
        leave-one-document-out, чтобы не выигрывали за счёт подгонки под 40 вопросов dev."""
        dev = self.corpus.split("dev")
        fuser = self.fuser()
        channels = fuser.channels
        has_rr = fuser.rerank is not None
        candidates = {}
        for rr in ([False, True] if has_rr else [False]):
            fixed = default_config(channels, rr)
            candidates[f"равные веса{' + reranker' if rr else ''}"] = (fixed, evaluate(dev, fuser.rank(dev, fixed)))
            tuned = coordinate_ascent(fuser, dev, channels, rr)
            candidates[f"подобранные веса{' + reranker' if rr else ''}"] = (
                tuned, leave_one_doc_out(fuser, dev, channels, rr))
        for name, (cfg, res) in candidates.items():
            print(f"{name:32s} dev R@5={res['all']['recall@5']:.4f} (для подобранных — LODO) cfg={cfg}", flush=True)
        name = max(candidates, key=lambda n: objective(candidates[n][1]))
        chosen = {"name": name, "cfg": candidates[name][0],
                  "selection": {n: r["all"] for n, (_, r) in candidates.items()}}
        (self.cfg.out / "config.json").write_text(json.dumps(chosen, indent=2, ensure_ascii=False))
        print("выбрано:", name, chosen["cfg"], flush=True)
        return chosen

    def load_config(self) -> dict:
        return json.loads((self.cfg.out / "config.json").read_text())

    # --- предсказания ----------------------------------------------------------------------------
    def predict(self, split: str, cfg: dict) -> dict[str, list[int]]:
        questions = self.corpus.split(split)
        ranked = self.fuser(with_rerank=bool(cfg.get("rr"))).rank(questions, cfg)
        rows = [{"question_id": q["question_id"], "page_ids": ranked[q["question_id"]]} for q in questions]
        validate(questions, rows, page_catalog(self.cfg.data / "pages.jsonl"))
        write_jsonl(self.cfg.out / f"{split}.jsonl", rows)
        print(f"{self.cfg.out / f'{split}.jsonl'}: {len(rows)} вопросов", flush=True)
        return ranked

    def first_stage_for_rerank(self, channels) -> dict:
        """Кандидаты для reranker'а: из равных и подобранных весов берём конфигурацию с большим Recall@K на dev."""
        dev = self.corpus.split("dev")
        options = [default_config(channels), coordinate_ascent(self.fuser(with_rerank=False), dev, channels)]
        recalls = [self.candidate_recall(c, self.cfg.rerank_k) for c in options]
        print(f"Recall@{self.cfg.rerank_k} первой стадии на dev: равные {recalls[0]:.4f}, подобранные {recalls[1]:.4f}",
              flush=True)
        return options[int(recalls[1] > recalls[0])]

    def candidate_recall(self, cfg: dict, k: int) -> float:
        """Recall@K первой стадии на dev — потолок для reranker'а."""
        dev = self.corpus.split("dev")
        fuser = self.fuser(with_rerank=False)
        hits = [len(set(q["relevant"]) & set(rank_pages(fuser.first_stage(q, cfg), k))) / len(q["relevant"])
                for q in dev]
        return sum(hits) / len(hits)

    # --- полный прогон ---------------------------------------------------------------------------
    def run_all(self) -> dict:
        questions = self.corpus.questions
        self.run_channels(questions)
        available = list(self.store.load_many(self.cfg.channels))
        print("готовые каналы:", available, flush=True)
        if self.cfg.rerank:
            first = self.first_stage_for_rerank(available)
            self.run_rerank(questions, first)
        chosen = self.select()
        self.predict("dev", chosen["cfg"])
        self.predict("test", chosen["cfg"])
        return chosen

    def search(self, split: str, recompute: bool = False) -> None:
        """Обработка запросов по готовым индексам и выбранной конфигурации (runs/config.json)."""
        chosen = self.load_config()
        cfg = chosen["cfg"]
        questions = self.corpus.split(split)
        self.cfg.channels = tuple(c for c, w in cfg["w"].items() if w)
        self.run_channels(questions, reuse_index=True, recompute=recompute)
        if cfg.get("rr"):
            self.run_rerank(questions, self.store.stats["rerank"]["first_stage_cfg"], recompute=recompute)
        self.predict(split, cfg)
