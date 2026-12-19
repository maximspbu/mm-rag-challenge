"""Реестр каналов первой стадии."""

from .base import Channel
from .bm25 import BM25Channel
from .dense_text import BGEChannel, Qwen3TextChannel
from .visual import (
                     ColQwen25Channel,
                     ColQwen35Channel,
                     EVIE8BChannel,
                     EVIEChannel,
                     Qwen3VLChannel,
                     Tomoro8BChannel,
                     TomoroChannel,
)

REGISTRY: dict[str, type[Channel]] = {
    c.name: c
    for c in (BM25Channel, BGEChannel, Qwen3TextChannel, ColQwen25Channel, TomoroChannel, ColQwen35Channel,
              Tomoro8BChannel, Qwen3VLChannel, EVIEChannel, EVIE8BChannel)
}

__all__ = ["Channel", "REGISTRY"]
