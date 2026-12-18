"""Запуск решения на Kaggle (GPU T4 ×2) из командной строки.

    python scripts/kaggle_run.py build     # только собрать код и ноутбук в runs/kaggle/dist/ (проверка без отправки)
    python scripts/kaggle_run.py push      # код → приватный датасет <user>/mmrag-code, ноутбук-обёртка → kernel
    python scripts/kaggle_run.py status    # статус ядра
    python scripts/kaggle_run.py output    # скачать runs/ из результатов ядра в runs/kaggle/output/

Нужен авторизованный Kaggle CLI (`kaggle auth login`). Ноутбук клонирует данные из репозитория курса,
ставит зависимости и вызывает `python -m mmrag run`. Переменная MMRAG_ARGS передаёт доп. аргументы CLI.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = ROOT / "runs" / "kaggle"
DIST = KAGGLE_DIR / "dist"
KAGGLE = os.environ.get("KAGGLE_BIN") or shutil.which("kaggle") or str(Path(sys.executable).with_name("kaggle"))
DATA_REPO = "https://github.com/spbuiinod2026/MMRagChallenge"
CODE_FILES = ["mmrag", "course", "pyproject.toml", "README.md"]


def kaggle(*args, capture=False):
    print("$ kaggle", " ".join(args), flush=True)
    res = subprocess.run([KAGGLE, *args], check=True, text=True, capture_output=capture)
    return res.stdout if capture else None


def username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    out = kaggle("config", "view", capture=True)
    for line in out.splitlines():
        if line.strip().startswith("- username:") or line.strip().startswith("username:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit("Не удалось узнать имя пользователя Kaggle: задайте KAGGLE_USERNAME")


def notebook(user: str, extra_args: str) -> nbformat.NotebookNode:
    cells = [
        nbformat.v4.new_markdown_cell(
            "# MM-RAG Challenge — запуск решения\n\nКод пакета `mmrag` подключён как датасет `mmrag-code`. "
            "Ноутбук только запускает CLI; вся логика — в пакете."),
        nbformat.v4.new_code_cell(f"""import os, shutil, subprocess, sys
CODE = "/kaggle/working/code"
DATA = "/kaggle/working/MMRagChallenge"
src = next(p for p in ["/kaggle/input/mmrag-code", "/kaggle/input/datasets/{user}/mmrag-code"] if os.path.exists(p))
shutil.copytree(src, CODE, dirs_exist_ok=True)
if not os.path.exists(DATA):
    subprocess.run(["git", "clone", "--depth", "1", "{DATA_REPO}", DATA], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", CODE + "[quant]"], check=True)
# старый torchao из образа Kaggle ломает импорт peft (нужен ColQwen2.5)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
# уже посчитанные каналы (если приложены к коду) — чтобы не пересчитывать их на GPU
if os.path.exists(CODE + "/seed_runs"):
    shutil.copytree(CODE + "/seed_runs", "/kaggle/working/runs", dirs_exist_ok=True)
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
from importlib.metadata import version
print({{p: version(p) for p in ["torch", "transformers", "sentence-transformers", "peft", "accelerate"]}})"""),
        nbformat.v4.new_code_cell(f"""import subprocess, sys
cmd = [sys.executable, "-m", "mmrag", "run", "--root", DATA, "--out", "/kaggle/working/runs"] + {extra_args.split()!r}
proc = subprocess.run(cmd, cwd=CODE)
print("exit code", proc.returncode)"""),
        nbformat.v4.new_code_cell("print(open('/kaggle/working/runs/report_tables.md').read())"),
        nbformat.v4.new_code_cell("""import shutil
shutil.rmtree("/kaggle/working/runs/index", ignore_errors=True)  # индексы большие и не нужны в выдаче
shutil.rmtree("/kaggle/working/MMRagChallenge", ignore_errors=True)
shutil.rmtree("/kaggle/working/code", ignore_errors=True)"""),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                           "language": "python"}})


def wait_dataset_ready(ref: str, timeout_s: int = 900) -> None:
    """Ядро монтирует последнюю *готовую* версию датасета — ждём, пока новая версия обработается."""
    deadline = time.time() + timeout_s
    time.sleep(10)
    while time.time() < deadline:
        status = kaggle("datasets", "status", ref, capture=True).strip().splitlines()[-1]
        print("датасет:", status, flush=True)
        if status == "ready":
            return
        time.sleep(15)
    raise SystemExit(f"датасет {ref} не стал ready за {timeout_s} с")


def build(user: str) -> tuple[Path, Path]:
    """Собирает в runs/kaggle/dist/ код (для датасета) и ноутбук-обёртку (для ядра)."""
    code, kernel = DIST / "code", DIST / "kernel"
    shutil.rmtree(DIST, ignore_errors=True)
    code.mkdir(parents=True)
    for name in CODE_FILES:
        src = ROOT / name
        (shutil.copytree(src, code / name, ignore=shutil.ignore_patterns("__pycache__")) if src.is_dir()
         else shutil.copy(src, code / name))
    seed = os.environ.get("MMRAG_SEED_RUNS")  # папка runs/ с готовыми scores/ и stats.json
    if seed:
        shutil.copytree(Path(seed) / "scores", code / "seed_runs" / "scores")
        shutil.copy(Path(seed) / "stats.json", code / "seed_runs" / "stats.json")
    (code / "dataset-metadata.json").write_text(json.dumps(
        {"title": "mmrag-code", "id": f"{user}/mmrag-code", "licenses": [{"name": "apache-2.0"}]}))
    kernel.mkdir()
    nbformat.write(notebook(user, os.environ.get("MMRAG_ARGS", "")), kernel / "run.ipynb")
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/mmrag-run", "title": "mmrag-run", "code_file": "run.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": os.environ.get("KAGGLE_MACHINE", "NvidiaTeslaT4"),
        "dataset_sources": [f"{user}/mmrag-code"], "competition_sources": [], "kernel_sources": []}, indent=2))
    return code, kernel


def push() -> None:
    user = username()
    code, kernel = build(user)
    exists = subprocess.run([KAGGLE, "datasets", "status", f"{user}/mmrag-code"], capture_output=True).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(code), "-m", "update", "-r", "zip", "-q")
    else:
        kaggle("datasets", "create", "-p", str(code), "-r", "zip", "-q")
    wait_dataset_ready(f"{user}/mmrag-code")
    kaggle("kernels", "push", "-p", str(kernel))


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "push"
    if cmd == "build":
        code, kernel = build(os.environ.get("KAGGLE_USERNAME", "user"))
        print(f"собрано: {code}, {kernel}")
    elif cmd == "push":
        push()
    elif cmd == "status":
        kaggle("kernels", "status", f"{username()}/mmrag-run")
    elif cmd == "output":
        out = KAGGLE_DIR / "output"
        out.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", f"{username()}/mmrag-run", "-p", str(out), "-o")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
