"""Вторая стадия: мультимодальный reranker по парам (вопрос, картинка + OCR страницы) для top-K страниц первой стадии.

* ``rerank`` — Qwen3-VL-Reranker-8B. Генерации нет: как в официальном скрипте модели, берётся скрытое состояние
  последнего токена и проецируется на разность строк lm_head для токенов «yes» и «no» — log-odds релевантности.
  Реализовано напрямую на transformers (у sentence-transformers 6.3 модель не загружается: в modules.json
  репозитория неверный путь к голове).
* ``nemo_rr1b``, ``nemo_rr8b`` — NVIDIA Nemotron-3.5-Rerank (кросс-энкодер с линейной головой, выдаёт логит
  релевантности), через ``sentence_transformers.CrossEncoder`` по примеру из карточки модели.
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .data import Corpus, page_text
from .fusion import Fuser, rank_pages
from .runtime import Timer, align_st_modules, gpu_peak_mib, gpu_reset, load_model, model_kwargs

SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
          'Note that the answer can only be "yes" or "no".')
INSTRUCT = "Given a question about a document, judge whether this document page contains the information needed to answer it."
IMAGE_FACTOR = 32
MIN_PIXELS = 4 * IMAGE_FACTOR**2
MAX_PIXELS = 1280 * IMAGE_FACTOR**2  # ≤1280 визуальных токенов на страницу


class Reranker:
    """Qwen3-VL-Reranker; общий цикл run/score для всех reranker'ов."""

    ocr_words = 250
    batch_size = 2

    def __init__(self, cfg: Config, corpus: Corpus, name: str = "rerank"):
        self.cfg, self.corpus, self.name = cfg, corpus, name
        self.model = None
        self.device, self.load_info = "cpu", {}

    @property
    def model_id(self) -> str:
        return self.cfg.model(self.name)

    @property
    def k(self) -> int:
        return self.cfg.rerank_k

    def doc_text(self, page: dict) -> str:
        return " ".join(page_text(page).split()[: self.ocr_words])

    def load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model_id = self.model_id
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
        doc_text = self.doc_text(page)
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
                scores[q["question_id"]] = self.score(q, rank_pages(fuser.first_stage(q, first_cfg), self.k))
            if i % 10 == 0:
                print(f"{self.name}: {i}/{len(questions)}, {timer.total:.0f} s", flush=True)
        stats = {"model": self.model_id, "k": self.k, "search_s": timer.total,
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


class NemotronReranker(Reranker):
    """Nemotron-3.5-Rerank через CrossEncoder: документ = картинка страницы + OCR (лучший режим в карточке)."""

    def __init__(self, cfg: Config, corpus: Corpus, name: str):
        super().__init__(cfg, corpus, name)
        self.big = "8B" in self.model_id
        self.fp32 = False

    @property
    def k(self) -> int:
        return min(self.cfg.rerank_k, 12) if self.big else self.cfg.rerank_k  # 8B — ~2,5 с на пару на двух T4

    def load(self) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        gpu_reset()
        over = {"dtype": torch.float32} if self.fp32 else None
        self.model, self.device, self.load_info = load_model(
            CrossEncoder, self.model_id, big=self.big, gpu=None if self.big else 0, overrides=over,
            trust_remote_code=True)
        self.load_info["aligned_st_modules"] = str(align_st_modules(self.model))
        self.load_info["patched_pooling"] = str(patch_split_pooling(self.model))
        self.torch = torch

    def score_pairs(self, question: str, pages: list[dict]) -> list[float]:
        docs = [{"image": self.corpus.image(p, self.cfg.vis_long_side), "text": self.doc_text(p) or "NULL"}
                for p in pages]
        with self.torch.inference_mode():
            ranked = self.model.rank(question, docs, batch_size=self.batch_size)
        out = [float("nan")] * len(docs)
        for r in ranked:
            out[r["corpus_id"]] = float(r["score"])
        if not np.isfinite(out).all():
            if self.big or self.fp32:
                raise FloatingPointError(f"{self.name}: NaN/inf в оценках (fp16)")
            print(f"{self.name}: NaN в fp16 — перезагрузка в fp32", flush=True)
            self.fp32 = True
            self.close()
            self.load()
            return self.score_pairs(question, pages)
        return out


def patch_split_pooling(model) -> int:
    """Nemotron-Rerank (model.py репозитория) усредняет скрытые состояния по attention_mask и умножает на голову
    `score`. При раскладке на две T4 скрытые состояния, маска и голова оказываются на разных картах — переносим
    маску и голову к скрытым состояниям. На одной карте ничего не меняем. Возвращает число пропатченных модулей."""
    import types

    import torch
    from transformers.modeling_outputs import SequenceClassifierOutputWithPast

    if len({p.device for p in model.parameters() if p.device.type == "cuda"}) < 2:
        return 0

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None, image_sizes=None, position_ids=None,
                **kwargs):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values,
                         image_sizes=image_sizes, position_ids=position_ids, **kwargs)
        hidden = out.last_hidden_state
        mask = attention_mask.to(hidden.device)
        pooled = hidden.masked_fill(~mask[..., None].bool(), 0).sum(1) / mask.sum(1)[:, None]
        logits = torch.nn.functional.linear(pooled.float(), self.score.weight.to(hidden.device).float())
        return SequenceClassifierOutputWithPast(logits=logits)

    n = 0
    for m in model.modules():
        if type(m).__name__.endswith("ForSequenceClassification") and hasattr(m, "score") and hasattr(m, "model"):
            bound = types.MethodType(forward, m)
            if hasattr(m, "_old_forward"):  # обёртка accelerate при device_map
                m._old_forward = bound
            else:
                m.forward = bound
            n += 1
    return n


RERANKERS = {"rerank": Reranker, "nemo_rr1b": NemotronReranker, "nemo_rr8b": NemotronReranker}


def make_reranker(name: str, cfg: Config, corpus: Corpus) -> Reranker:
    return RERANKERS[name](cfg, corpus, name)
