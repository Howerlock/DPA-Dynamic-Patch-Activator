#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
# Create a release fixture only by training the three checked-in examples.
set -euo pipefail
[[ $# == 2 ]] || { echo 'Usage: bash tools/package-ru.sh TRAINER_DIR NEW_OUTPUT_DIRECTORY' >&2; exit 2; }
trainer=$(realpath -e "$1")
dest=$(realpath -m "$2")
[[ ! -e $dest && ! -L $2 ]] || { echo 'Choose a fresh output path.' >&2; exit 2; }
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cmp trainer/ru.jsonl "$trainer/trainer/ru.jsonl"
cmp trainer/ru_demo.py "$trainer/trainer/ru_demo.py"
"$trainer/dpa-trainer" demo "$tmp/generated"
dir="$tmp/dpa-ru-smoke"
mkdir "$dir"
install -m644 "$tmp/generated/banks/ru-smoke.dpa" "$dir/"
install -m644 "$tmp/generated/results.json" examples/check_ru.py trainer/ru.jsonl LICENSE "$dir/"
install -m644 docs/RU_SMOKE.md "$dir/README.md"
install -m644 examples/NOTICE.md "$dir/NOTICE.md"
(cd "$dir" && sha256sum LICENSE NOTICE.md README.md check_ru.py results.json ru-smoke.dpa ru.jsonl >SHA256SUMS)
mkdir "$dest"
tar -C "$tmp" --sort=name --mode='u=rwX,go=rX' --mtime=@0 --numeric-owner --owner=0 --group=0 -cf - dpa-ru-smoke |
  gzip -n -6 >"$dest/dpa-ru-smoke-0.5.0.tar.gz"
(cd "$dest" && sha256sum dpa-ru-smoke-0.5.0.tar.gz >SHA256SUMS)
