"""Вторая стадия: мультимодальный reranker Qwen3-VL-Reranker по парам (вопрос, картинка + OCR страницы)
для top-K страниц первой стадии.

Генерации нет: как в официальном скрипте модели, берётся скрытое состояние последнего токена и проецируется на
разность строк lm_head для токенов «yes» и «no» — получается log-odds релевантности. Реализовано напрямую на
transformers (у sentence-transformers 6.3 модель не загружается: в modules.json репозитория неверный путь к голове).
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .data import Corpus, page_text
from .fusion import Fuser, rank_pages
from .runtime import Timer, gpu_peak_mib, gpu_reset, model_kwargs

SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
          'Note that the answer can only be "yes" or "no".')
INSTRUCT = "Given a question about a document, judge whether this document page contains the information needed to answer it."
IMAGE_FACTOR = 32
MIN_PIXELS = 4 * IMAGE_FACTOR**2
MAX_PIXELS = 1280 * IMAGE_FACTOR**2  # ≤1280 визуальных токенов на страницу


class Reranker:
    ocr_words = 250
    batch_size = 2

    def __init__(self, cfg: Config, corpus: Corpus):
        self.cfg, self.corpus = cfg, corpus
        self.model = None
        self.device, self.load_info = "cpu", {}

    def load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model_id = self.cfg.model("rerank")
        gpu_reset()
        last = None
        for mode in [None, "8bit", "4bit"]:
            self.device, kw = model_kwargs(big="8B" in model_id, mode=mode)
            try:
                lm = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
                break
            except Exception as exc:  # noqa: BLE001 — следующий режим загрузки
                print(f"загрузка {model_id} в режиме {mode} не удалась: {exc}", flush=True)
                last = exc
                gpu_reset()
        else:
            raise last
        if "device_map" not in kw:
            lm.to(self.device)
        lm.eval()
        self.load_info = {k: str(v) for k, v in kw.items()}
        self.processor = AutoProcessor.from_pretrained(model_id, padding_side="left")
        vocab = self.processor.tokenizer.get_vocab()
        head = lm.get_output_embeddings().weight
        self.direction = (head[vocab["yes"]] - head[vocab["no"]]).detach().float()
        self.backbone = lm.model
        self.model = lm
        self.torch = torch

    def messages(self, question: str, page: dict) -> list[dict]:
        image = self.corpus.image(page, self.cfg.vis_long_side)
        doc_text = " ".join(page_text(page).split()[: self.ocr_words])
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [
                {"type": "text", "text": "<Instruct>: " + INSTRUCT},
                {"type": "text", "text": "<Query>:"},
                {"type": "text", "text": question},
                {"type": "text", "text": "\n<Document>:"},
                {"type": "image", "image": image, "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
                {"type": "text", "text": doc_text or "NULL"},
            ]},
        ]

    def score_pairs(self, question: str, pages: list[dict]) -> list[float]:
        from qwen_vl_utils import process_vision_info

        torch = self.torch
        convs = [self.messages(question, p) for p in pages]
        texts = [self.processor.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
        images, _ = process_vision_info(convs, image_patch_size=16)
        inputs = self.processor(text=texts, images=images, padding=True, do_resize=False, return_tensors="pt")
        first = next(self.backbone.parameters()).device
        inputs = {k: v.to(first) for k, v in inputs.items()}
        with torch.inference_mode():
            hidden = self.backbone(**inputs).last_hidden_state[:, -1]
            scores = hidden.float() @ self.direction.to(hidden.device)
        return scores.cpu().tolist()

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
        pages = self.corpus.doc_pages[q["doc_id"]]
        out = np.full(len(pages), np.nan)
        for i in range(0, len(candidates), self.batch_size):
            batch = candidates[i : i + self.batch_size]
            out[batch] = self.score_pairs(q["question"], [pages[c] for c in batch])
        return out

    def close(self) -> None:
        self.model = self.backbone = None
        gpu_reset()
