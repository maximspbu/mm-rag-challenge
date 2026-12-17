"""Признаки структуры вопроса (без обучения, одинаковые правила для всех вопросов).

* ``pos`` — явные ссылки на страницы/слайды: «page 15», «pages 3 and 4», «slide four», «first page»,
  «last page», «first 10 pages». Номер N сопоставляется и с page_id = N-1, и с напечатанным номером страницы.
* ``ref`` — «Figure N» / «Table N»: страницы, где встречается подпись с этим номером.
"""

from __future__ import annotations

import re

import numpy as np

from .data import Corpus, page_text
from .text import ORDINALS, to_number

_PAGE_REF = re.compile(
    r"\b(?:pages?|slides?|p\.)\s+((?:\d+|[a-z]+)(?:\s*(?:,|and|&|-|to)\s*(?:pages?\s+|slides?\s+)?(?:\d+|[a-z]+))*)")
_ORDINAL_REF = re.compile(r"\b(first|second|third|fourth|fifth|last)\s+(?:page|slide)\b")
_FIRST_N = re.compile(r"\bfirst\s+(\d+|[a-z]+)\s+(?:pages|slides)\b")
_RANGE = re.compile(r"\d+\s*(?:-|to)\s*\d+")
_CAPTION = {"figure": r"fig(?:ure)?\.?", "table": r"table"}


def printed_page_number(page: dict) -> int | None:
    """Номер страницы из колонтитула: строка «12», «Page 12», «12 of 40» в первых/последних строках OCR."""
    lines = [line.strip() for line in page_text(page).splitlines() if line.strip()]
    for line in lines[:2] + lines[-3:]:
        low = line.lower()
        m = re.fullmatch(r"(?:page\s*)?(\d{1,3})(?:\s*(?:of|/)\s*\d+)?", low) or re.search(
            r"\bpage\s+(\d{1,3})\s+of\s+\d+", low)
        if m:
            return int(m.group(1))
    return None


def referenced_numbers(question: str, n_pages: int) -> tuple[list[int], int | None]:
    """Номера страниц из вопроса (с единицы) и N из «first N pages»."""
    low = question.lower()
    nums: list[int] = []
    for m in _PAGE_REF.finditer(low):
        vals = [v for v in (to_number(x) for x in re.findall(r"\d+|[a-z]+", m.group(1))) if v]
        if _RANGE.search(m.group(1)) and len(vals) == 2 and vals[1] > vals[0]:
            vals = list(range(vals[0], vals[1] + 1))
        nums += vals
    for m in _ORDINAL_REF.finditer(low):
        nums.append(n_pages if m.group(1) == "last" else ORDINALS[m.group(1)])
    m = _FIRST_N.search(low)
    first_n = to_number(m.group(1)) if m else None
    return nums, first_n


class StructureFeatures:
    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.printed = {(p["doc_id"], p["page_id"]): printed_page_number(p) for p in corpus.pages}
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, q: dict) -> tuple[np.ndarray, np.ndarray]:
        if q["question_id"] not in self._cache:
            self._cache[q["question_id"]] = self._compute(q)
        return self._cache[q["question_id"]]

    def _compute(self, q: dict) -> tuple[np.ndarray, np.ndarray]:
        doc = q["doc_id"]
        pages = self.corpus.doc_pages[doc]
        n = len(pages)
        pos, ref = np.zeros(n), np.zeros(n)
        nums, first_n = referenced_numbers(q["question"], n)
        for v in nums:
            if 1 <= v <= n:
                pos[v - 1] = 1.0
            for p in pages:
                if self.printed[(doc, p["page_id"])] == v:
                    pos[p["page_id"]] = 1.0
        if first_n:
            pos[: min(n, first_n)] = np.maximum(pos[: min(n, first_n)], 0.3)
        low = q["question"].lower()
        for kind, pattern in _CAPTION.items():
            for m in re.finditer(rf"\b{kind}\s+(\d+)", low):
                rx = re.compile(rf"\b{pattern}\s*{m.group(1)}\b", re.I)
                for p in pages:
                    if rx.search(page_text(p)):
                        ref[p["page_id"]] = 1.0
        return pos, ref
