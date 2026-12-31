#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
set -euo pipefail
root=$(dirname "$(realpath "$0")")
if ! command -v python3 >/dev/null; then
    echo "DPA needs Python 3.11 or newer." >&2
    exit 2
fi
exec python3 -I -B "$root/src/distribution/install.py" "$@"
