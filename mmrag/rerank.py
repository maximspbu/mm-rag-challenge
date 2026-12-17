"""Вторая стадия: мультимодальный reranker (Qwen3-VL-Reranker) по парам (вопрос, картинка + OCR страницы)
для top-K страниц первой стадии. Генерации нет — модель выдаёт только оценку релевантности."""

from __future__ import annotations

import numpy as np

from .config import Config
from .data import Corpus, page_text
from .fusion import Fuser, rank_pages
from .runtime import Timer, gpu_peak_mib, gpu_reset, load_model

PROMPT = "Judge whether the document page (image and text) contains the information needed to answer the question."


class Reranker:
    ocr_words = 250
    batch_size = 4

    def __init__(self, cfg: Config, corpus: Corpus):
        self.cfg, self.corpus = cfg, corpus
        self.model = None

    def load(self):
        from sentence_transformers import CrossEncoder

        model_id = self.cfg.model("rerank")
        gpu_reset()
        self.model, self.device, self.load_info = load_model(CrossEncoder, model_id, big="8B" in model_id,
                                                             trust_remote_code=True)

    def run(self, questions, fuser: Fuser, first_cfg: dict) -> tuple[dict[str, np.ndarray], dict]:
        if self.model is None:
            self.load()
        timer = Timer()
        scores = {}
        for i, q in enumerate(questions, 1):
            with timer.lap():
                scores[q["question_id"]] = self.score(q, rank_pages(fuser.first_stage(q, first_cfg), self.cfg.rerank_k))
            if i % 10 == 0:
                print(f"rerank: {i}/{len(questions)}, {timer.total:.0f} s", flush=True)
        stats = {"model": self.cfg.model("rerank"), "k": self.cfg.rerank_k, "search_s": timer.total,
                 "p95_ms": timer.p95_ms, "queries": len(questions), "peak_vram_mib": gpu_peak_mib(),
                 "device": self.device, "load": self.load_info, "first_stage_cfg": first_cfg}
        return scores, stats

    def score(self, q: dict, candidates: list[int]) -> np.ndarray:
        import torch

        pages = self.corpus.doc_pages[q["doc_id"]]
        out = np.full(len(pages), np.nan)
        for i in range(0, len(candidates), self.batch_size):
            batch = candidates[i : i + self.batch_size]
            pairs = [(q["question"], {"image": self.corpus.image(pages[c], self.cfg.vis_long_side),
                                      "text": " ".join(page_text(pages[c]).split()[: self.ocr_words])})
                     for c in batch]
            with torch.inference_mode():
                pred = self.model.predict(pairs, prompt=PROMPT, batch_size=self.batch_size, show_progress_bar=False)
            out[batch] = np.asarray(pred, dtype=np.float64)
        return out

    def close(self):
        self.model = None
        gpu_reset()
