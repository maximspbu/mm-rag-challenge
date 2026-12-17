"""Загрузка репозитория модели с Hugging Face параллельными диапазонами по 8 МБ (для медленных и рвущихся сетей).

    python scripts/hf_fetch.py BAAI/bge-large-en-v1.5 [--include "*.json,model.safetensors"] → models/BAAI__bge-large-en-v1.5
"""

import argparse
import fnmatch
import json
import os
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CHUNK = 8 * 1024 * 1024


def tree(repo, path=""):
    url = f"https://huggingface.co/api/models/{repo}/tree/main" + (f"/{path}" if path else "")
    for item in json.load(urllib.request.urlopen(url, timeout=60)):
        if item["type"] == "directory":
            yield from tree(repo, item["path"])
        else:
            yield item["path"], item.get("lfs", {}).get("size", item.get("size", 0))


def fetch_range(job) -> bool:
    """Докачивает кусок [start, end] с места обрыва; curl обрывается, если скорость < 2 КБ/с дольше 45 с."""
    url, out, start, end = job
    need = end - start + 1
    for _ in range(300):
        have = os.path.getsize(out) if os.path.exists(out) else 0
        if have > need:
            os.remove(out)
            have = 0
        if have == need:
            return True
        with open(out, "ab") as f:
            subprocess.run(["curl", "-sL", "-y", "45", "-Y", "2000", "-r", f"{start + have}-{end}", url], stdout=f)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo")
    ap.add_argument("--include", default="*")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--out", default="models")
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    include, exclude = a.include.split(","), [x for x in a.exclude.split(",") if x]
    dst = os.path.join(a.out, a.repo.replace("/", "__"))
    files = [(p, s) for p, s in tree(a.repo)
             if any(fnmatch.fnmatch(p, g) for g in include) and not any(fnmatch.fnmatch(p, g) for g in exclude)]
    jobs, plan = [], []
    for path, size in files:
        final = os.path.join(dst, path)
        os.makedirs(os.path.dirname(final), exist_ok=True)
        if os.path.exists(final) and os.path.getsize(final) == size:
            continue
        if size == 0:
            open(final, "wb").close()
            continue
        url = f"https://huggingface.co/{a.repo}/resolve/main/{path}"
        parts = [(url, f"{final}.part{s:012d}", s, min(s + CHUNK, size) - 1) for s in range(0, size, CHUNK)]
        jobs += parts
        plan.append((final, size, parts))
    print(f"{a.repo}: {len(files)} файлов, {sum(s for _, s in files) / 2**20:.0f} МиБ, кусков {len(jobs)}", flush=True)
    with ThreadPoolExecutor(a.threads) as ex:
        if not all(ex.map(fetch_range, jobs)):
            raise SystemExit("не все куски скачались — запустите ещё раз, загрузка продолжится")
    for final, size, parts in plan:
        with open(final, "wb") as w:
            for _, part, _, _ in parts:
                with open(part, "rb") as r:
                    w.write(r.read())
                os.remove(part)
        assert os.path.getsize(final) == size, final
    print("готово:", dst)


if __name__ == "__main__":
    main()
