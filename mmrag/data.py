"""Корпус страниц и вопросы: загрузка, текст страницы, пространственный чанкинг, картинки."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from course.challenge import read_jsonl


def page_text(page: dict) -> str:
    """OCR страницы; если OCR пуст — тексты блоков в порядке чтения."""
    text = page.get("ocr_text", "").strip()
    if not text:
        text = "\n".join(b["text"].strip() for b in page.get("blocks", []) if b["text"].strip())
    return text


def page_title(page: dict) -> str:
    lines = [line.strip() for line in page_text(page).splitlines() if line.strip()]
    return lines[0][:120] if lines else ""


def page_chunks(page: dict, words: int = 160, stride: int = 100) -> list[str]:
    """Куски страницы: таблицы целиком + скользящее окно по словам. Заголовок страницы добавляется в каждый
    кусок, кроме первого, чтобы кусок не терял контекст."""
    title = page_title(page)
    chunks = [
        title + "\n" + " ".join(b["text"].split()[:400])
        for b in page.get("blocks", [])
        if b["type"] == "table" and len(b["text"].split()) > 5
    ]
    tokens = page_text(page).split()
    if not tokens:
        return chunks or [""]
    for start in range(0, max(1, len(tokens) - words + stride), stride):
        piece = " ".join(tokens[start : start + words])
        chunks.append(piece if start == 0 else title + "\n" + piece)
    return chunks


@dataclass
class Corpus:
    pages: list[dict]
    questions: list[dict]
    data_dir: Path

    @classmethod
    def load(cls, data_dir: Path, splits=("dev", "test")) -> Corpus:
        pages = list(read_jsonl(data_dir / "pages.jsonl"))
        questions = []
        for split in splits:
            for q in read_jsonl(data_dir / f"{split}.jsonl"):
                questions.append({**q, "split": split})
        return cls(pages, questions, data_dir)

    @cached_property
    def doc_pages(self) -> dict[str, list[dict]]:
        out = defaultdict(list)
        for p in self.pages:
            out[p["doc_id"]].append(p)
        for doc, pages in out.items():
            pages.sort(key=lambda p: p["page_id"])
            if [p["page_id"] for p in pages] != list(range(len(pages))):
                raise ValueError(f"{doc}: page_id должны идти подряд с нуля")
        return dict(out)

    def split(self, name: str) -> list[dict]:
        return [q for q in self.questions if q["split"] == name]

    def n_pages(self, doc_id: str) -> int:
        return len(self.doc_pages[doc_id])

    def image(self, page: dict, long_side: int = 1280):
        from PIL import Image

        img = Image.open(self.data_dir / page["image"]).convert("RGB")
        w, h = img.size
        scale = long_side / max(w, h) if long_side else 1.0
        if abs(scale - 1) > 0.05:
            img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
        return img
