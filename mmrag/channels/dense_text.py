"""Плотные текстовые эмбеддинги по OCR.

* ``bge`` — воспроизводит baseline: BGE-large, OCR целой страницы (512 токенов), CLS, инструкция для запроса.
* ``qwen3_text`` — Qwen3-Embedding-4B по кускам страницы и странице целиком; оценка страницы = max по её кускам.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data import page_chunks, page_text
from ..runtime import load_model
from .base import Channel


class DenseTextChannel(Channel):
    query_prefix = ""
    max_seq_length = 512
    batch_size = 16

    def units(self, page: dict) -> list[str]:
        raise NotImplementedError

    def load_model(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model, self.device, self.load_info = load_model(SentenceTransformer, self.model_id, gpu=self.gpu)
        self.model.max_seq_length = self.max_seq_length

    def build_index(self) -> None:
        texts, docs, pids = [], [], []
        for doc, pages in self.corpus.doc_pages.items():
            for p in pages:
                for u in self.units(p):
                    texts.append(u)
                    docs.append(doc)
                    pids.append(p["page_id"])
        order = np.argsort([len(t) for t in texts])  # батчи из текстов близкой длины
        emb = self.model.encode([texts[i] for i in order], batch_size=self.batch_size, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=True)
        self.index = {"emb": emb[np.argsort(order)].astype(np.float16), "doc": np.array(docs), "page": np.array(pids)}

    def save_index(self, path: Path) -> None:
        np.savez(path, **self.index)

    def load_index(self, path: Path) -> None:
        with np.load(path) as f:
            self.index = {k: f[k] for k in f.files}

    def score(self, q: dict) -> np.ndarray:
        qv = self.model.encode([self.query_prefix + q["question"]], normalize_embeddings=True, convert_to_numpy=True)[0]
        rows = np.flatnonzero(self.index["doc"] == q["doc_id"])
        sims = self.index["emb"][rows].astype(np.float32) @ qv.astype(np.float32)
        out = np.full(self.corpus.n_pages(q["doc_id"]), -1e9)
        np.maximum.at(out, self.index["page"][rows], sims)
        return out


class BGEChannel(DenseTextChannel):
    name = "bge"
    query_prefix = "Represent this sentence for searching relevant passages: "

    def units(self, page):
        return [page["ocr_text"]]


class Qwen3TextChannel(DenseTextChannel):
    name = "qwen3_text"
    query_prefix = ("Instruct: Given a question about a document, retrieve the document page passages that "
                    "contain the answer\nQuery: ")
    max_seq_length = 1024
    batch_size = 8

    def units(self, page):
        return [page_text(page)] + page_chunks(page)
