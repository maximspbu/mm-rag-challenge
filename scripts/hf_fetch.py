"""Загрузка репозитория модели с Hugging Face параллельными диапазонами по 8 МБ (для медленных/рвущихся сетей).

python tools/hf_fetch.py BAAI/bge-large-en-v1.5 [--include model.safetensors,*.json] → models/BAAI__bge-large-en-v1.5
"""
import argparse, fnmatch, json, os, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor

CHUNK = 8 * 1024 * 1024

def tree(repo, path=""):
    url = f"https://huggingface.co/api/models/{repo}/tree/main" + (f"/{path}" if path else "")
    items = json.load(urllib.request.urlopen(url, timeout=60))
    for it in items:
        if it["type"] == "directory":
            yield from tree(repo, it["path"])
        else:
            yield it["path"], it.get("lfs", {}).get("size", it.get("size", 0))

def get(job):
    url, out, s, e = job
    need = e - s + 1
    for _ in range(300):
        have = os.path.getsize(out) if os.path.exists(out) else 0
        if have > need:
            os.remove(out); have = 0
        if have == need:
            return True
        subprocess.run(["curl", "-sL", "-y", "45", "-Y", "2000", "-r", f"{s + have}-{e}", url], stdout=open(out, "ab"))
    return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("--include", default="*"); ap.add_argument("--exclude", default="")
    ap.add_argument("--out", default="models"); ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    inc, exc = a.include.split(","), [x for x in a.exclude.split(",") if x]
    dst = os.path.join(a.out, a.repo.replace("/", "__"))
    files = [(p, s) for p, s in tree(a.repo) if any(fnmatch.fnmatch(p, g) for g in inc) and not any(fnmatch.fnmatch(p, g) for g in exc)]
    jobs, plan = [], []
    for p, size in files:
        final = os.path.join(dst, p)
        os.makedirs(os.path.dirname(final), exist_ok=True)
        if os.path.exists(final) and os.path.getsize(final) == size:
            continue
        url = f"https://huggingface.co/{a.repo}/resolve/main/{p}"
        parts = [(url, f"{final}.part{s:012d}", s, min(s + CHUNK, size) - 1) for s in range(0, max(size, 1), CHUNK)]
        if size == 0:
            open(final, "wb").close(); continue
        jobs += parts; plan.append((final, size, parts))
    print(f"{a.repo}: {len(files)} файлов, {sum(s for _, s in files) / 2**20:.0f} МиБ, кусков {len(jobs)}", flush=True)
    with ThreadPoolExecutor(a.threads) as ex:
        ok = list(ex.map(get, jobs))
    assert all(ok), "не все куски скачались"
    for final, size, parts in plan:
        with open(final, "wb") as w:
            for _, part, _, _ in parts:
                w.write(open(part, "rb").read()); os.remove(part)
        assert os.path.getsize(final) == size, final
    print("готово:", dst)

if __name__ == "__main__":
    main()
