# DPA 0.5.0 Developer Alpha · External engine notices

## DPA

Copyright (c) 2026 SEKAI | EVA Engineering contributors

SPDX-License-Identifier: MPL-2.0

The following notice applies to each original DPA source file in this kit,
including DPA documentation and build metadata without inline comments.

This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this
file, You can obtain one at https://mozilla.org/MPL/2.0/.

The corresponding DPA sources and build scripts are included in src/.
See LICENSE for the full Mozilla Public License 2.0. Other components
retain their own terms.

## Trainer and example

The [standalone trainer](trainer/THIRD_PARTY.md) and [demonstration](examples/NOTICE.md)
have their own notices. The corresponding source and three original example pairs
are provided in this repository. Other banks have independent terms.

## Third-party components

The native adapters were compiled against the pinned llama.cpp, server, common and GGML headers
from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). The two
revisions are b13368 (7b923e60af99239b876f33c192b736623ab573cf) and
b13815 (68ce80193ffd7c679953756ccc2c1d6486b7ad9d). Their MIT notices are
included in licenses/llama.cpp-b13368-LICENSE and licenses/llama.cpp-b13815-LICENSE.
No upstream model engine, GGML backend, NVIDIA library, driver or toolkit
ships in this archive.

Linux, glibc, libstdc++, libgcc, OpenSSL libcrypto, Bash, Python, the installed
host application, optional Python dependencies and model data are supplied
separately. Each remains subject to its respective license. The optional CPU
trainer installs packages into a separate user environment on explicit request.
No model, trained bank, tokenizer, training dataset or server is bundled.

The Transformers serve adapter checks installed Transformers 5.26.0 files
and registers callbacks in the selected process. Transformers, PyTorch,
FastAPI, Uvicorn and their dependencies are provided by the operator.
The archive includes no source files or binaries from those packages.

The vLLM adapter registers a process-local general plugin and verifies
selected source hashes of the operator's vLLM 0.36.0 installation. The
archive includes original DPA integration code, fixture generation code
and hashes. vLLM, its kernels and dependencies are supplied separately.

The SGLang adapter registers a temporary sglang.srt.plugins entry point
for the selected command. The archive contains DPA code and compatibility
hashes for SGLang 1.0.1. SGLang, FlashAttention, their kernels, sources
and other runtime dependencies are supplied separately by the operator.

The CUDA Graphs adapter includes original DPA kernels written in Triton.
The installed engine environment provides PyTorch, Triton, CUDA and
the compiler toolchain. None of these dependencies ship in the kit.
