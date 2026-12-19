"""Визуальные каналы по картинке страницы.

* ``colqwen25``, ``tomoro``, ``colqwen35`` — late interaction (ColPali-подход): эмбеддинг на каждый патч страницы и токен
  вопроса, оценка MaxSim. Модели: vidore/colqwen2.5-v0.2,
  TomoroAI/tomoro-colqwen3-embed-4b, athrael-soju/colqwen3.5-4.5B-v3; ``tomoro8b`` — TomoroAI/tomoro-colqwen3-embed-8b.
* ``evie``, ``evie8b`` — tencent/EVIE-4.5B и EVIE-8B (ColQwen3.5, Matryoshka-голова 2048D): храним первые
  ``dim`` измерений с перенормировкой, как в карточке модели.
* ``qwen3vl`` — Qwen3-VL-Embedding: один вектор на страницу из картинки и OCR вместе.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data import page_text
from ..runtime import align_mixed_dtypes, align_st_modules, load_model, pin_heads_to_input_device
from .base import Channel


class MultiVectorChannel(Channel):
    index_suffix = ".pt"
    batch_size = 4
    dim: int | None = None  # обрезка Matryoshka-эмбеддингов до первых dim измерений

    def _cut(self, e):
        if self.dim is None:
            return e
        import torch

        return torch.nn.functional.normalize(e[..., : self.dim].float(), dim=-1)

    def load_model(self) -> None:
        from sentence_transformers import MultiVectorEncoder

        self.model, self.device, self.load_info = load_model(
            MultiVectorEncoder, self.model_id, big=self.big, gpu=None if self.big else self.gpu, trust_remote_code=True
        )
        self.load_info["mixed_dtype_modules"] = str(align_mixed_dtypes(self.model))
        self.load_info["pinned_heads"] = str(pin_heads_to_input_device(self.model))
        self.load_info["aligned_st_modules"] = str(align_st_modules(self.model))

    def build_index(self) -> None:
        import torch

        self.index = {}
        for doc, pages in self.corpus.doc_pages.items():
            embs = []
            for i in range(0, len(pages), self.batch_size):
                imgs = [self.corpus.image(p, self.cfg.vis_long_side) for p in pages[i : i + self.batch_size]]
                with torch.inference_mode():
                    out = self.model.encode_document(imgs, batch_size=self.batch_size)
                for e in out:
                    e = self._cut(e)
                    if not torch.isfinite(e).all():
                        raise FloatingPointError(f"NaN/inf в эмбеддинге страницы {doc} (переполнение fp16)")
                    embs.append(e.to("cpu", torch.float16))
            self.index[doc] = embs
            print(f"{self.name}: {doc} {len(embs)} стр.", flush=True)

    def save_index(self, path: Path) -> None:
        import torch

        torch.save(self.index, path)

    def load_index(self, path: Path) -> None:
        import torch

        self.index = torch.load(path)

    def score(self, q: dict) -> np.ndarray:
        import torch

        with torch.inference_mode():
            qe = [self._cut(e) for e in self.model.encode_query([q["question"]])]
            ref = qe[0]
            de = [e.to(ref.device, ref.dtype) for e in self.index[q["doc_id"]]]
            return self.model.similarity(qe, de)[0].float().cpu().numpy()


class ColQwen25Channel(MultiVectorChannel):
    name = "colqwen25"


class TomoroChannel(MultiVectorChannel):
    name = "tomoro"


class ColQwen35Channel(MultiVectorChannel):
    name = "colqwen35"


class Tomoro8BChannel(MultiVectorChannel):
    name = "tomoro8b"
    big = True


class EVIEChannel(MultiVectorChannel):
    name = "evie"
    dim = 512  # ViDoRe V3: 65,90 против 66,02 у полных 2048D, индекс в 4 раза меньше


class EVIE8BChannel(MultiVectorChannel):
    name = "evie8b"
    big = True
    dim = 512


class Qwen3VLChannel(Channel):
    name = "qwen3vl"
    big = True
    query_prompt = "Retrieve the document page (image and text) that answers the question."
    ocr_words = 300

    def load_model(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.big = "8B" in self.model_id
        self.model, self.device, self.load_info = load_model(
            SentenceTransformer, self.model_id, big=self.big, gpu=None if self.big else self.gpu
        )

    def build_index(self) -> None:
        import torch

        self.index = {}
        for doc, pages in self.corpus.doc_pages.items():
            rows = []
            for p in pages:
                item = {
                    "image": self.corpus.image(p, self.cfg.vis_long_side),
                    "text": " ".join(page_text(p).split()[: self.ocr_words]),
                }
                with torch.inference_mode():
                    e = self.model.encode([item], batch_size=1, normalize_embeddings=True, convert_to_numpy=True)[0]
                if not np.isfinite(e).all():
                    raise FloatingPointError("NaN в эмбеддинге страницы (переполнение fp16)")
                rows.append(e.astype(np.float16))
            self.index[doc] = np.stack(rows)
            print(f"{self.name}: {doc} {len(rows)} стр.", flush=True)

    def save_index(self, path: Path) -> None:
        np.savez(path, **self.index)

    def load_index(self, path: Path) -> None:
        with np.load(path) as f:
            self.index = {k: f[k] for k in f.files}

    def score(self, q: dict) -> np.ndarray:
        import torch

        with torch.inference_mode():
            qv = self.model.encode(
                [q["question"]], prompt=self.query_prompt, normalize_embeddings=True, convert_to_numpy=True
            )[0]
        return self.index[q["doc_id"]].astype(np.float32) @ qv.astype(np.float32)
