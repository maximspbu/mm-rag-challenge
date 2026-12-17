"""Токенизация для BM25 и словари числительных."""

from __future__ import annotations

import re

STOP = frozenset(
    """a an the of in on at to for from by with and or is are was were be been being what which who whom whose
    how many much does do did has have had this that these those it its as according document report page pages
    there their they them than then into about please give list answer me show shown any all can could would
    should will shall i you your we our us his her he she not no yes""".split()
)
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10}
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str, drop_stop: bool = False) -> list[str]:
    """Нижний регистр, числа с разделителями как один токен («1,234.5» → «1234.5»), грубое удаление -s."""
    out = []
    for tok in _TOKEN.findall(text.lower()):
        tok = tok.replace(",", "")
        if drop_stop and tok in STOP:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


def query_tokens(question: str) -> list[str]:
    """Токены вопроса без стоп-слов + числительные словами как цифры («nine» → «9»)."""
    toks = tokenize(question, drop_stop=True)
    toks += [str(NUMBER_WORDS[w]) for w in _TOKEN.findall(question.lower()) if w in NUMBER_WORDS]
    return toks


def to_number(token: str) -> int | None:
    token = token.lower()
    if token.isdigit():
        return int(token)
    return NUMBER_WORDS.get(token) or ORDINALS.get(token)
