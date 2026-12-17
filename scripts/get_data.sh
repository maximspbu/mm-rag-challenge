#!/usr/bin/env bash
# Скачивает данные курса (data/: pages.jsonl, dev.jsonl, test.jsonl, images/) из репозитория задания.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f data/pages.jsonl ] && { echo "data/ уже есть"; exit 0; }
tmp=$(mktemp -d)
git clone --depth 1 https://github.com/spbuiinod2026/MMRagChallenge "$tmp/course"
cp -R "$tmp/course/data" data
rm -rf "$tmp"
echo "data/: $(wc -l < data/pages.jsonl) страниц"
