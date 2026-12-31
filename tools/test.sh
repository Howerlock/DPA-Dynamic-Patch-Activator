#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
cmake -S src/plugin -B "$tmp/sdk" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX="$tmp/install"
cmake --build "$tmp/sdk" --parallel 2
ctest --test-dir "$tmp/sdk" --output-on-failure
cmake --install "$tmp/sdk"
cp src/engine-adapters/generic/dpa_qwen4.h "$tmp/install/include/"
python3 -I -B src/engine-adapters/conformance/conformance.py --sdk "$tmp/install" --build-driver "$tmp/reference"
