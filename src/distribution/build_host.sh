#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
# Maintainer only. No host executable, runtime or model is built or redistributed.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
unset DPA_PYTHON
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(realpath -m "${1:?usage: build_host.sh NEW_DIR HEADER_ROOT}")
headers=$(realpath -e "${2:?missing header root}")
cd "$src"
(cd "$headers"; sha256sum --quiet -c "$src/engine-adapters/external/HEADERS.sha256")
mkdir -- "$out"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/dpa-host.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
cmake -S plugin -B "$tmp/sdk" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$out" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$tmp/sdk" --parallel 2
ctest --test-dir "$tmp/sdk" --output-on-failure
cmake --install "$tmp/sdk"
mkdir "$out"/{bin,licenses,src}
install -m644 engine-adapters/generic/dpa_qwen4.h "$out/include/"
python3 -I -B engine-adapters/conformance/conformance.py --sdk "$out" --build-driver "$out/bin/dpa-reference"
for tag in b13368 b13815; do
    api="$headers/$tag-src"
    "${CXX:-g++}" -std=c++17 -fPIC -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
        -shared -DDPA_BUILD=${tag#b} -Iplugin -isystem "$api/include" -isystem "$api/ggml/include" \
        -isystem "$api/tools/server" -isystem "$api/src" -isystem "$api/common" -isystem "$api/tools/mtmd" \
        -isystem "$api/vendor" engine-adapters/external/llama_host.cpp \
        -L"$out/lib" -Wl,-rpath,'$ORIGIN' -ldpa_plugin -ldl -lcrypto -o "$out/lib/dpa-$tag.so"
    cp "$api/LICENSE" "$out/licenses/llama.cpp-$tag-LICENSE"
done
cp --parents core/include/dpa/core/bank.h model-adapters/qwen4/include/dpa/models/{qwen4,qwen4_resident}.h \
    plugin/{CMakeLists.txt,plugin.cpp,symbols.map,dpa_plugin.h,dpa.py,check.py,README.md,ggml/dpa_ggml.h} \
    training/adapters/bank_wire.py engine-adapters/generic/dpa_qwen4.h \
    engine-adapters/external/{activate,llama_host.cpp,llama_request.h,sekai_dpa_external.py,dpa_hf_serve.py,dpa_hf_tp.py,dpa_queue.py,dpa_graph.py,dpa_vllm.py,vllm_pins.json,dpa_sglang.py,sglang_pins.json,llama_pins.json,HEADERS.sha256,README.md,START_RU.md,THIRD_PARTY.md} \
    engine-adapters/conformance/{conformance.py,driver.c} \
    engine-adapters/llama.cpp/runtime/{gguf_identity.py,extended.py} \
    engine-adapters/serving/{dpa_serving.py,dpa_worker.py,check_upstream.py} \
    engine-adapters/transformers/{dpa_hf_cli.py,dpa_hf.py,dpa_transformers.py,test_adapter.py} \
    qualification/{test_public_alpha.py,test_hf_tp.py,test_serve_queue.py,test_graph_rows.py,make_vllm_fixture.py,test_vllm_serve.py,test_hf_serve.py,test_host_api.py,test_host_history.py,test_external_shell.py,test_external_link.py,test_external_layers.py,test_external_llama.py,test_external_python.py} \
    distribution/{dpa,dpa_local.py,host_attach.py,host_example.py,main.py,install.sh,install.py,quickstart.py,session.py,trainer_setup.py,test_session.py,LICENSE,build_host.sh} "$out/src/"
install -m755 distribution/{dpa,install.sh} "$out/"
cp distribution/LICENSE engine-adapters/external/{activate,README.md,START_RU.md,THIRD_PARTY.md} "$out/"
cd "$out"
./dpa doctor
./dpa self-test
find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
./install.sh --check
echo "Host ready: $out"
