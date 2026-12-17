"""BM25 по OCR: страница целиком + max по кускам страницы. IDF считается внутри документа —
поиск всегда идёт в одном документе, и частотность термина в нём важнее глобальной."""

from __future__ import annotations

import math
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from ..data import page_chunks, page_text
from ..fusion import zscore
from ..text import query_tokens, tokenize
from .base import Channel


class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(t) for t in docs_tokens]
        self.len = np.array([len(t) for t in docs_tokens], dtype=np.float64)
        self.avgdl = max(1.0, float(self.len.mean())) if len(docs_tokens) else 1.0
        self.df = Counter(t for toks in docs_tokens for t in set(toks))
        self.n = len(docs_tokens)

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(self.n)
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avgdl)
        for term in set(query):
            df = self.df.get(term)
            if not df:
                continue
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            f = np.array([tf.get(term, 0) for tf in self.tf], dtype=np.float64)
            out += idf * f * (self.k1 + 1) / (f + norm)
        return out


class BM25Channel(Channel):
    name = "bm25"
    uses_gpu = False
    index_suffix = ".pkl"

    def build_index(self) -> None:
        self.index = {}
        for doc, pages in self.corpus.doc_pages.items():
            chunks, owner = [], []
            for p in pages:
                for c in page_chunks(p):
                    chunks.append(tokenize(c))
                    owner.append(p["page_id"])
            self.index[doc] = (BM25([tokenize(page_text(p)) for p in pages]), BM25(chunks), np.array(owner))

    def save_index(self, path: Path) -> None:
        path.write_bytes(pickle.dumps(self.index))

    def load_index(self, path: Path) -> None:
        self.index = pickle.loads(path.read_bytes())

    def score(self, q: dict) -> np.ndarray:
        pages_bm25, chunks_bm25, owner = self.index[q["doc_id"]]
        qt = query_tokens(q["question"])
        by_chunk = np.zeros(pages_bm25.n)
        np.maximum.at(by_chunk, owner, chunks_bm25.scores(qt))
        return zscore(pages_bm25.scores(qt)) + zscore(by_chunk)
