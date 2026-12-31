# DPA plugin 0.1.0 (experimental ABI 1)
Linux CPU library, POSIX reader, GCC/Clang C++20, CMake 3.20+, OpenSSL Crypto.
Python 3 for tests and optional ctypes client. No NInfer, CUDA, model or bank in the SDK.
From the extracted source root:

    cmake -S plugin -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/sdk"
    cmake --build build
    ctest --test-dir build --output-on-failure
    cmake --install build

Load libdpa_plugin.so.1 through the installed C header or Python dpa.Plugin.
Keep trusted identity and registry data in the host. Authenticate the actual model,
tokenizer and PLE configuration independently before passing the expected hashes.
Host names select DPANB001 BF16 banks. No legacy DPACMP01 or silent conversions.
The library validates the bank against supplied identities. A file name is insufficient.

    from dpa import Plugin
    api = Plugin("/absolute/path/sdk/lib/libdpa_plugin.so.1")
    with api.prepare(root, manifest, ["DPA.ru"]) as snapshot:
        rows = snapshot.values()  # FP32, 128 columns, zero sentinel included
        indices, hits, history = snapshot.stage(tokens)
        # Pass history only for the next committed chunk of this sequence.

The manifest contains model_sha256, tokenizer_sha256, ple_sha256 (lowercase hex),
fingerprint (uint64), vocab, eos and entries mapping logical names to SHA256 strings.
See check.py for a synthetic standalone example. The host supplies a trusted bank
directory. Admission control, total process limits, authentication and asynchronous
preparation are host responsibilities. The phase budget covers each of two payload
bounds separately, not total resident memory. Check dpa_v1_error() on failure.
Handles are immutable and may be shared until all consumers finish. Do not close
while in use. Namespace caches by domain plus engine/model numeric policy. Retain
the old handle until speculative verification, device transfers and requests finish.
Do not mix sequence IDs in one call. Roll back history after rejected draft tokens.

Each output index selects one 128-float row per head, 16 heads per token. Stage
uses exact causal keys, never physical PLE row IDs. Base embeddings remain host-owned.
Adapters choose the numerical integration policy. The GGML CPU example uses
separate FP32 key/value corrections before normalization. It differs in rounding
from NInfer resident composition before BF16. No cross-engine logit parity claimed.

The optional ABI 1 function dpa_v1_copy_index exports the exact resident
projection used by stage. Query its size with null output and zero capacity.
Pass a buffer of that many uint32_t words on the second call. Each 19-word
record contains current, previous, older and 16 head row IDs. Keys are sorted
lexicographically. Zero selects the zero vector. Snapshot.index() wraps both
calls and returns an independent copy. Older ABI 1 libraries still support
the original API. The external GPU graph adapter requires the extension.

Optional graph test against a separately built shared ggml CPU library (tested
llama.cpp 5e2a182d83913362371493031fe8f3a0c3aa1d82), absolute paths:

    bash plugin/ggml/test.sh "$PWD/sdk" "$GGML_INCLUDE" "$GGML_LIB"

Requires host allocation, decoded F32 weights, one text sequence, fixed tokens
per graph. Rebuild on batch changes. The smoke uses small synthetic projections.
Do not attach to quantized production graphs as-is. Full llama.cpp integration
requires validated GGUF identity mapping, native input staging, graph reuse,
cache and MTP isolation, device kernels, full-vocabulary tests and benchmarks.
