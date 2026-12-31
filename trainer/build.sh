#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
# Build with a local compiler or reuse the verified RC2 SDK.
set -euo pipefail
[[ $# == 1 || $# == 2 ]] || { echo "usage: bash trainer/build.sh NEW_DIR [EXTRACTED_RC2]" >&2; exit 2; }
repo=$(cd "$(dirname "$0")/.." && pwd)
dest=$(realpath -m "$1")
[[ ! -e $dest && ! -L $1 ]] || { echo 'Choose a new output directory.' >&2; exit 2; }
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
lib=libdpa_plugin.so.0.1.0
if [[ $# == 2 ]]; then
    sdk=$(realpath -e "$2")
    (cd "$sdk" && sha256sum --quiet -c SHA256SUMS)
    for rel in plugin/plugin.cpp plugin/CMakeLists.txt plugin/dpa_plugin.h plugin/symbols.map \
       core/include/dpa/core/bank.h model-adapters/qwen4/include/dpa/models/{qwen4,qwen4_resident}.h; do
        cmp "$sdk/src/$rel" "$repo/src/$rel"
    done
    binary="$sdk/lib/$lib"
else
    cmake -S "$repo/src/plugin" -B "$tmp/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib
    cmake --build "$tmp/build" --parallel 2
    ctest --test-dir "$tmp/build" --output-on-failure
    binary="$tmp/build/$lib"
fi
kit="$tmp/kit"
mkdir -p "$kit/lib"
install -m755 "$binary" "$kit/lib/$lib"
cd "$repo"
cp --parents LICENSE trainer/{build.sh,cli.py,ru_demo.py,ru.jsonl,README.md,THIRD_PARTY.md,dpa-trainer} \
   src/{plugin/{CMakeLists.txt,check.py,plugin.cpp,symbols.map,dpa.py,dpa_plugin.h,ggml/dpa_ggml.h,README.md},core/include/dpa/core/bank.h,model-adapters/qwen4/include/dpa/models/{qwen4,qwen4_resident}.h,distribution/trainer_setup.py,training/adapters/bank_wire.py,engine-adapters/transformers/{test_adapter,dpa_hf_cli,dpa_transformers}.py} "$kit/"
install -m755 trainer/dpa-trainer "$kit/dpa-trainer"
cp trainer/{README.md,THIRD_PARTY.md} "$kit/"
cd "$kit"
find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS
sha256sum --quiet -c SHA256SUMS
mkdir -- "$dest"
cp -a . "$dest/"
