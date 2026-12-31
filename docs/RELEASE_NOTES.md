# DPA 0.5.0 Developer Alpha

SEKAI | EVA Engineering · Linux x86-64 · External engines · RC2

Select Qwen4 PLE banks in a request to your existing inference server.
The server loads the model and controls generation. DPA adds vectors at
the PLE stage and keeps the original weights intact. Change banks between
requests without reloading the model. A running request keeps its revision.

This release is for developers testing integrations on trusted local
systems. Bring a supported host, a compatible model and matching banks,
or create a small working example locally. The archive includes the DPA
runtime, native and Python adapters, sources and an optional trainer.
No engine, weights, trained bank or training corpus is bundled.

## What the author observed

In everyday Russian conversations the author noticed an improvement with a
trained RU bank. In a blinded review by one AI, RU won 7 of 200 pairs on
NInfer and base won 2, with 191 ties. On the public llama.cpp adapter, RU
won 3 and base won 8, with 189 ties. The benefit was small on NInfer and
did not carry over consistently to llama.cpp. This is an early integration
alpha. The evaluation bank is separate from the RU Smoke installation test.

## Verify and extract

Use Bash 4.4+ on Linux x86-64 with glibc 2.36+, GCC 12 level libstdc++,
libcrypto.so.3, Python 3.11+ and the runtime required by your host.
Compare the archive digest with a trusted copy of these notes. SHA-256
checks file integrity and does not authenticate the publisher.

    grep '  dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz$' SHA256SUMS | sha256sum -c -
    tar -xzf dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz
    cd dpa-0.5.0-host
    ./install.sh --check

Expect 0 → 16 → 0 active heads in the synthetic check. The kit runs
from the extracted directory. Optional installation and removal are
described in README.md and START_RU.md inside the kit.

## Connect your server

In its existing environment, use the name of the installed command.
For example, with a supported llama-server build and style.dpa in a
directory containing banks made for that exact GGUF, run

    ./dpa doctor llama-server
    source ./activate llama-server --banks /path/to/banks
    llama-server -m /path/to/model.gguf --port 8080

Keep your normal startup parameters. The first connection requires
starting the host with the extension. After startup, send a normal JSON
request to /v1/chat/completions with your server's model identifier.

    {"model":"local","messages":[{"role":"user","content":"Hello"}],"dpa_banks":["style"]}

An empty list selects base. Omission uses pinned defaults, or base if
there are none. The X-DPA-Domain header identifies the selection. To
confirm a hit, activate with --trace and look for nonzero hits on a known
trigger. Replacing a file atomically in the catalog affects new requests.
Run dpa-off to restore the command in this shell for future launches.

## Try a first bank

The example needs a working Transformers 5.26.0 serving environment and
CPython 3.11–3.14 with venv. In a fresh Bash session in the kit directory,
use a new destination outside the kit.

    ./dpa doctor transformers
    ./dpa setup-hf
    ./dpa demo --example "$HOME/dpa-example"
    source ./activate transformers --banks "$HOME/dpa-example/banks" --trace
    transformers serve "$HOME/dpa-example/model" --host 127.0.0.1 --port 8765 --device cpu --attn-implementation eager --dtype float32

When ready, run this from a second terminal in the same kit directory.

    ./dpa demo --check-api "$HOME/dpa-example"

This checks the real HTTP path for base, the newly trained sample bank
and a return to base. The example uses random weights and placeholder
text. It tests integration without making a language quality claim.
Stop the demo server with Ctrl+C and run dpa-off in its shell.

The optional setup-hf command downloads trainer dependencies unless given
--wheelhouse DIR. The serving environment stays separate. For your own
bank, see the positive JSONL training example in the kit. A bank trained
for an HF checkpoint cannot be assumed to work with a converted GGUF.

## Compatibility and limits

See [EXTERNAL_ENGINES.md](EXTERNAL_ENGINES.md) for the tested builds,
requirements, API routes, cache behavior and limits. The host must expose
a supported PLE computation. A compatible HTTP schema alone is insufficient.

* llama.cpp b13368 and b13815 have build-specific integration checks.
  The trained-bank run with a populated Qwen4Exp 35B-A3B Q8_0 table used
  b13815 CUDA 13.5 on two RTX 2080 Ti cards. Use a complete local GGUF.
  Batched and serial output can differ even with greedy decoding.
* Transformers serve 5.26.0 has text API tests with miniature models.
  Synchronized torchrun applications have separate tensor-parallel tests.
* vLLM 0.36.0 and SGLang 1.0.1 have single-rank NVIDIA tests with
  synthetic three-block Qwen4Exp models, including mixed selections and
  CUDA Graphs. Multi-rank serving and full 35B HF models are unverified.
* Text only. No verified MTP, speculative decoding, LoRA or multimodal
  integration. Cache isolation and simultaneous execution depend on the
  host profile. The Transformers serving worker serializes generation.

## Artifact

* File — dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz
* Size — 349786 bytes
* SHA-256 — 08d33ca6a6db98dbc8685a6205015bf35495095470985e4868cb9172e7712b79
* DPA build provenance ID — 4f891bda22ffbc5bc70f18a203ba74a6b7759bd0

## License and source

Copyright (c) 2026 SEKAI | EVA Engineering contributors

The original DPA code and documentation in this release are available
under the [Mozilla Public License 2.0](https://www.mozilla.org/MPL/2.0/)
(MPL-2.0). The extracted directory includes the full text in `LICENSE`
and the corresponding source in `src/`. For build instructions see
the Maintainers section of `README.md`. Run `./dpa license` offline to
read the terms and component notices.

Commercial use and redistribution are permitted. If you distribute a binary,
make the corresponding covered source, including modifications, available
to recipients under MPL-2.0 and tell them how to obtain it. Preserve the
applicable notices. Separate files containing no covered code can have
different terms.

See `THIRD_PARTY.md` and `licenses/` for third-party terms. Check licenses
for models, tokenizers, datasets and separate banks independently.
