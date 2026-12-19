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


def load_model(cls, model_id: str, big: bool = False, gpu: int | None = None, overrides: dict | None = None,
               **extra):
    """Загружает модель sentence-transformers. Для 8B пробует по очереди: авто-режим → 8 бит → 4 бита.
    overrides — поверх аргументов from_pretrained (например, {"dtype": torch.float32})."""
    last = None
    for mode in ([None, "8bit", "4bit"] if big and n_gpus() else [None]):
        device, kw = model_kwargs(big, mode, gpu)
        kw.update(overrides or {})
        try:
            model = cls(model_id, device=None if "device_map" in kw else device, model_kwargs=kw, **extra)
            return model, device, {k: str(v) for k, v in kw.items()}
        except Exception as exc:  # noqa: BLE001 — пробуем следующий режим
            print(f"загрузка {model_id} в режиме {mode} не удалась: {exc}", flush=True)
            last = exc
            gpu_reset(gpu)
    raise last


def align_mixed_dtypes(model) -> int:
    """Модулям, чьи веса не в основном dtype модели, приводит вход к их dtype, а выход — обратно к dtype входа.

    Нужно для ColQwen3.5 на T4: при загрузке в fp16 веса линейного внимания (Gated DeltaNet) остаются в fp32,
    а вход приходит в fp16 — `F.linear` падает с «Half != float». Возвращает число модулей с хуками.
    """
    from collections import Counter

    import torch

    sizes = Counter()
    for p in model.parameters():
        sizes[p.dtype] += p.numel()
    if len(sizes) < 2:
        return 0
    main = sizes.most_common(1)[0][0]

    def cast(x, dtype):
        return x.to(dtype) if torch.is_tensor(x) and x.is_floating_point() and x.dtype != dtype else x

    def pre_hook(module, args, kwargs):
        first = next((a for a in list(args) + list(kwargs.values()) if torch.is_tensor(a) and a.is_floating_point()),
                     None)
        module._mmrag_in_dtype = None if first is None else first.dtype
        dtype = module._mmrag_own_dtype
        return tuple(cast(a, dtype) for a in args), {k: cast(v, dtype) for k, v in kwargs.items()}

    def post_hook(module, args, kwargs, out):
        back = module._mmrag_in_dtype
        if back is None:
            return out
        if isinstance(out, tuple):
            return tuple(cast(o, back) for o in out)
        return cast(out, back)

    n = 0
    for module in model.modules():
        own = [p for p in module.parameters(recurse=False) if p.is_floating_point()]
        if own and own[0].dtype != main:
            module._mmrag_own_dtype = own[0].dtype
            module.register_forward_pre_hook(pre_hook, with_kwargs=True)
            module.register_forward_hook(post_hook, with_kwargs=True)
            n += 1
    return n



HEAD_MODULES = ("embedding_proj_layer", "custom_text_proj")


def pin_heads_to_input_device(model, target=None) -> int:
    """При раскладке модели на несколько GPU переносит выход проекционной головы на устройство входа.

    Нужно для Tomoro 8B на двух T4: голова оказывается на cuda:1, а `attention_mask` остаётся на cuda:0,
    и код модели падает на `embeddings * attention_mask`. Возвращает число модулей с хуками.
    """
    import torch

    if target is None:
        devices = {p.device for p in model.parameters() if p.device.type == "cuda"}
        if len(devices) < 2:
            return 0
        target = next(p.device for p in model.parameters())

    def move(out):
        if torch.is_tensor(out):
            return out.to(target)
        if isinstance(out, tuple):
            return tuple(move(o) for o in out)
        return out

    n = 0
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in HEAD_MODULES:
            module.register_forward_hook(lambda m, a, out: move(out))
            n += 1
    return n


def _move(x, device):
    import torch

    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: _move(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_move(v, device) for v in x)
    return x


def align_st_modules(model) -> int:
    """Модель sentence-transformers, разложенная на несколько GPU: перед каждым модулем после трансформера
    (Dense, Pooling, Normalize, MultiVectorMask) переносит его вход на устройство этого модуля.

    Без этого голова EVIE-8B / Nemotron-Rerank-8B получает скрытые состояния с cuda:1, а её веса и маска
    внимания лежат на cuda:0. Возвращает число модулей с хуками.
    """
    devices = {p.device for p in model.parameters() if p.device.type == "cuda"}
    if len(devices) < 2:
        return 0
    first = next(p.device for p in model.parameters())
    n = 0
    for module in list(model._modules.values())[1:]:
        params = list(module.parameters())
        target = params[0].device if params else first
        module.register_forward_pre_hook(lambda m, args, target=target: tuple(_move(a, target) for a in args))
        n += 1
    return n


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
