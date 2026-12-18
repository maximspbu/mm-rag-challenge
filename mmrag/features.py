"""Признаки структуры вопроса (без обучения, одинаковые правила для всех вопросов).

* ``pos`` — явные ссылки на страницы/слайды: «page 15», «pages 3 and 4», «slide four», «first page»,
  «last page», «first 10 pages». Номер N сопоставляется и с page_id = N-1, и с напечатанным номером страницы.
* ``ref`` — «Figure N» / «Table N»: страницы, где встречается подпись с этим номером.
* ``cap`` — то же, но только настоящая подпись: строка начинается с «Figure N:» / «Table N.», а не упоминание в тексте.
* ``sec`` — «Unit N», «Chapter N», «Section N», «Lesson N», «Module N», «Week N», «Part N» (и перечисления
  «units 4, 5, and 6»): страницы, где строка начинается с такого заголовка.
* ``out`` — страницы вне диапазона «first N pages» (для штрафа).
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
_SECTION_KINDS = r"unit|chapter|section|lesson|module|week|part"
_NUM_LIST = rf"(?:\d+|[a-z]+)(?:\s*(?:,\s*and|,|and|&|-|to)\s*(?:(?:{_SECTION_KINDS})s?\s+)?(?:\d+|[a-z]+))*"
_SECTION_REF = re.compile(rf"\b({_SECTION_KINDS})s?\s+({_NUM_LIST})")
FEATURES = ("pos", "ref", "cap", "sec", "out")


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


def section_refs(question: str) -> list[tuple[str, int]]:
    """(«unit», 4), … из «units 4, 5, and 6», «Chapter two». Диапазоны «units 2-4» раскрываются."""
    out = []
    for m in _SECTION_REF.finditer(question.lower()):
        vals = [v for v in (to_number(x) for x in re.findall(r"\d+|[a-z]+", m.group(2))) if v]
        if _RANGE.search(m.group(2)) and len(vals) == 2 and vals[1] > vals[0]:
            vals = list(range(vals[0], vals[1] + 1))
        out += [(m.group(1), v) for v in vals]
    return out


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

    def __call__(self, q: dict) -> dict[str, np.ndarray]:
        """Признаки страниц документа вопроса: {"pos", "ref", "cap", "sec", "out"} → массивы длины n_pages."""
        if q["question_id"] not in self._cache:
            self._cache[q["question_id"]] = self._compute(q)
        return self._cache[q["question_id"]]

    def _compute(self, q: dict) -> dict[str, np.ndarray]:
        doc = q["doc_id"]
        pages = self.corpus.doc_pages[doc]
        texts = [page_text(p) for p in pages]
        n = len(pages)
        f = {k: np.zeros(n) for k in FEATURES}
        nums, first_n = referenced_numbers(q["question"], n)
        for v in nums:
            if 1 <= v <= n:
                f["pos"][v - 1] = 1.0
            for p in pages:
                if self.printed[(doc, p["page_id"])] == v:
                    f["pos"][p["page_id"]] = 1.0
        if first_n:
            f["pos"][: min(n, first_n)] = np.maximum(f["pos"][: min(n, first_n)], 0.3)
            f["out"][min(n, first_n):] = 1.0
        low = q["question"].lower()
        for kind, pattern in _CAPTION.items():
            for m in re.finditer(rf"\b{kind}\s+(\d+)", low):
                mention = re.compile(rf"\b{pattern}\s*{m.group(1)}\b", re.I)
                caption = re.compile(rf"^\s*{pattern}\s*{m.group(1)}\s*[:.|]", re.I | re.M)
                for i, t in enumerate(texts):
                    if mention.search(t):
                        f["ref"][i] = 1.0
                    if caption.search(t):
                        f["cap"][i] = 1.0
        for kind, v in section_refs(q["question"]):
            heading = re.compile(rf"^\W*{kind}\s*{v}\b", re.I | re.M)
            for i, t in enumerate(texts):
                if heading.search(t):
                    f["sec"][i] = 1.0
        return f
