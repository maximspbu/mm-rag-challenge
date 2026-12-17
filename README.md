# MM-RAG Challenge — гибридный мультимодальный поиск страниц

Задача: по английскому вопросу и `doc_id` вернуть 5 самых релевантных страниц документа. Ответ может быть в тексте,
таблицах, графиках, картинках. Метрика — Macro Recall@5. Условия курса — в [docs/TASK.md](docs/TASK.md).

## Архитектура

```
             ┌─ bm25        BM25 по OCR (страница + куски, IDF внутри документа)          ─┐
             ├─ bge         BGE-large по OCR страницы (baseline курса)                      │
 вопрос ──►  ├─ qwen3_text  Qwen3-Embedding-4B по кускам страницы, max по кускам           ├─► z-score ─► Σ wᵢ·zᵢ ─► top-K ─► Qwen3-VL-Reranker ─► top-5
 + doc_id    ├─ colqwen25   ColQwen2.5 (late interaction, MaxSim по патчам картинки)        │   внутри    + структура         (картинка + OCR)
             ├─ tomoro      ColQwen3-4B (Tomoro), late interaction по картинке              │   документа   вопроса
             └─ qwen3vl     Qwen3-VL-Embedding-8B: картинка + OCR в одном векторе          ─┘
```

* **Каналы оценивают все страницы документа.** Документы короткие (16–88 страниц), поэтому отдельного шага отбора
  кандидатов нет, и в первой стадии ничего не теряется.
* **Слияние.** Оценки каждого канала z-нормируются внутри документа и складываются с весами. Добавляются признаки
  структуры вопроса: явные «page 15», «slide four», «first page», «first 10 pages» (сверяются и `page_id`, и номер из
  колонтитула) и «Figure N» / «Table N» (страницы с такой подписью).
* **Reranking.** Qwen3-VL-Reranker оценивает пары (вопрос, картинка страницы + OCR) для top-K страниц первой стадии.
  Итог внутри top-K: z(слияние) + w·z(reranker).
* **Выбор конфигурации на dev.** Веса подбираются покоординатным подъёмом. Dev маленький (40 вопросов, 7 документов),
  поэтому подобранные веса оцениваются leave-one-document-out и сравниваются с равными весами. Побеждает лучшая
  перекрёстная оценка, итог пишется в `runs/config.json`.
* **Без генерации.** Все модели работают только как энкодеры или скореры. Нет описаний картинок, переформулировок
  запросов и тестовой разметки.

Код (`mmrag/`):

| Модуль | Что делает |
|---|---|
| `data.py` | корпус, текст страницы, пространственный чанкинг, загрузка картинок |
| `text.py`, `features.py` | токенизация BM25; признаки структуры вопроса |
| `channels/` | каналы первой стадии: общий интерфейс `Channel` (индекс → поиск) и реализации |
| `fusion.py`, `rerank.py` | слияние каналов, вторая стадия |
| `tuning.py`, `evaluation.py` | подбор весов, leave-one-document-out, метрики (совпадают с `evaluate.py` курса) |
| `runtime.py` | GPU: загрузка моделей с запасными режимами, замеры времени и пиковой видеопамяти |
| `pipeline.py`, `cli.py`, `report.py` | оркестрация, командная строка, таблицы для отчёта |

**GPU.** Модели до 4B параметров идут по одной на карту, при двух GPU — параллельно. 8B-модели (Qwen3-VL-Embedding,
Qwen3-VL-Reranker) в fp16 раскладываются на две T4 (`device_map="auto"`). На одной карте 16 ГБ они грузятся в 8 бит
(bitsandbytes), если не выйдет — в 4 бита. На T4 используется fp16 и SDPA-внимание: bf16 и flash-attention там нет.

## Запуск

```bash
./scripts/get_data.sh                 # данные курса → data/
uv venv -p 3.12 && uv pip install -e ".[quant,dev]"
python -m mmrag run          # индексы → поиск dev+test → reranker → выбор конфигурации → runs/test.jsonl + отчёт
python evaluate.py runs/dev.jsonl
python submit.py --check
```

Раздельно:

```bash
python -m mmrag index                          # индексы страниц всех каналов → runs/index/
python -m mmrag search --split test --recompute  # обработка запросов по готовым индексам и runs/config.json
python -m mmrag tune                           # заново выбрать конфигурацию по runs/scores/
python -m mmrag report                         # runs/report_tables.md: конфигурации, категории, ресурсы, ошибки
```

Полезные опции: `--channels bm25,tomoro` (подмножество каналов), `--no-rerank`, `--rerank-k 20`,
`--force qwen3vl` (пересчитать канал), `--no-parallel`. Модель любого канала можно заменить переменной окружения,
например `MMRAG_MODEL_QWEN3VL=Qwen/Qwen3-VL-Embedding-2B`. Без GPU работает канал `bm25` (~2 с на весь корпус).

**Kaggle.** `python scripts/kaggle_run.py push` загружает код приватным датасетом `mmrag-code` и запускает
ноутбук-обёртку на GPU T4 ×2. Затем `status` показывает статус, а `output` скачивает `runs/`. Нужен `kaggle auth login`.

**Медленная сеть.** `python scripts/hf_fetch.py <repo>` качает веса параллельными диапазонами по 8 МБ в `models/`.

Тесты: `pytest -q`.

## Результаты

См. [REPORT.md](REPORT.md).
