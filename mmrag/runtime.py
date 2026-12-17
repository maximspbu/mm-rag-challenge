"""Устройства, загрузка моделей с запасными режимами, замеры времени и видеопамяти."""

from __future__ import annotations

import gc
import math
import time
from contextlib import contextmanager


def _torch():
    try:
        import torch

        return torch
    except ImportError:
        return None


def n_gpus() -> int:
    torch = _torch()
    return torch.cuda.device_count() if torch is not None and torch.cuda.is_available() else 0


def _gpus(gpu):
    return [gpu] if gpu is not None else list(range(n_gpus()))


def gpu_reset(gpu: int | None = None) -> None:
    """Освобождает кэш и сбрасывает пик памяти. gpu=None — все карты."""
    gc.collect()
    torch = _torch()
    for i in _gpus(gpu):
        with torch.cuda.device(i):
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(i)


def gpu_peak_mib(gpu: int | None = None) -> float | None:
    if not n_gpus():
        return None
    torch = _torch()
    return sum(torch.cuda.max_memory_allocated(i) for i in _gpus(gpu)) / 2**20


def sync(gpu: int | None = None) -> None:
    torch = _torch()
    for i in _gpus(gpu):
        torch.cuda.synchronize(i)


def p95(values: list[float]) -> float | None:
    values = sorted(values)
    return values[math.ceil(0.95 * len(values)) - 1] if values else None


def device_and_dtype(gpu: int | None = None):
    torch = _torch()
    if n_gpus():
        major = torch.cuda.get_device_capability(gpu or 0)[0]
        # T4 (sm75) не умеет bf16 аппаратно → fp16; Ampere+ → bf16
        return (f"cuda:{gpu}" if gpu is not None else "cuda"), (torch.bfloat16 if major >= 8 else torch.float16)
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def model_kwargs(big: bool = False, mode: str | None = None, gpu: int | None = None):
    """Аргументы from_pretrained. Для 8B-моделей (big=True) режимы:
    full — целиком на одну карту (≥24 ГБ); split — fp16 по всем GPU (device_map="auto");
    8bit / 4bit — квантование bitsandbytes на одну карту (влезает в 16 ГБ)."""
    torch = _torch()
    device, dtype = device_and_dtype(gpu)
    kw = {"dtype": dtype}
    if device.startswith("cuda"):
        kw["attn_implementation"] = "sdpa"  # flash-attention на T4 нет
        if big:
            total = torch.cuda.get_device_properties(gpu or 0).total_memory / 2**30
            if mode is None:
                mode = "full" if total >= 24 else ("split" if n_gpus() >= 2 and gpu is None else "8bit")
            if mode == "split":
                kw["device_map"] = "auto"
            elif mode in ("8bit", "4bit"):
                from transformers import BitsAndBytesConfig

                kw["quantization_config"] = (
                    BitsAndBytesConfig(load_in_8bit=True) if mode == "8bit" else
                    BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype))
                kw["device_map"] = {"": gpu or 0}
    return device, kw


def load_model(cls, model_id: str, big: bool = False, gpu: int | None = None, **extra):
    """Загружает модель sentence-transformers. Для 8B пробует по очереди: авто-режим → 8 бит → 4 бита."""
    last = None
    for mode in ([None, "8bit", "4bit"] if big and n_gpus() else [None]):
        device, kw = model_kwargs(big, mode, gpu)
        try:
            model = cls(model_id, device=None if "device_map" in kw else device, model_kwargs=kw, **extra)
            return model, device, {k: str(v) for k, v in kw.items()}
        except Exception as exc:  # noqa: BLE001 — пробуем следующий режим
            print(f"загрузка {model_id} в режиме {mode} не удалась: {exc}", flush=True)
            last = exc
            gpu_reset(gpu)
    raise last


class Timer:
    """Секундомер с синхронизацией CUDA: время GPU-работы учитывается целиком."""

    def __init__(self, gpu: int | None = None):
        self.gpu = gpu
        self.laps: list[float] = []

    @contextmanager
    def lap(self):
        if n_gpus():
            sync(self.gpu)
        start = time.perf_counter()
        yield
        if n_gpus():
            sync(self.gpu)
        self.laps.append(time.perf_counter() - start)

    @property
    def total(self) -> float:
        return sum(self.laps)

    @property
    def p95_ms(self) -> float | None:
        v = p95(self.laps)
        return None if v is None else 1000 * v
