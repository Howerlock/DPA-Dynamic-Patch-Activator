#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
# Package only a freshly built DPA host and matching trainer. No network.
set -euo pipefail
umask 077
[[ $# == 2 ]] || { echo 'Usage: bash tools/package.sh HEADER_ROOT NEW_DIRECTORY' >&2; exit 2; }
repo=$(cd "$(dirname "$0")/.." && pwd)
headers=$(realpath -e "$1")
dest=$(realpath -m "$2")
[[ ! -e $dest && ! -L $2 ]] || { echo 'Choose a new directory.' >&2; exit 2; }
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export PYTHONDONTWRITEBYTECODE=1
unset DPA_PYTHON
cd "$repo"
host=dpa-0.5.0-host
trainer=dpa-trainer-0.5.0
bash src/distribution/build_host.sh "$tmp/$host" "$headers"
bash trainer/build.sh "$tmp/$trainer" "$tmp/$host"
cmp LICENSE "$tmp/$host/LICENSE"
for f in licenses/llama.cpp-*-LICENSE; do cmp "$f" "$tmp/$host/$f"; done
mkdir "$tmp/dist"
pack() {
    local name=$1 file=$2
    (cd "$tmp/$name" && sha256sum --quiet -c SHA256SUMS)
    tar -C "$tmp" --sort=name --mtime=@0 --numeric-owner --owner=0 --group=0 -cf - "$name" |
        gzip -n -6 >"$tmp/dist/$file"
}
pack "$host" dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz
pack "$trainer" dpa-trainer-0.5.0-alpha-linux-x86_64.tar.gz
(cd "$tmp/dist" && sha256sum *.tar.gz > SHA256SUMS && sha256sum -c SHA256SUMS)
mkdir "$dest"
cp "$tmp/dist/"* "$dest/"
