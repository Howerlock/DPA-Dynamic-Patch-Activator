# DPA · Dynamic Patch Activator

**One Qwen4 model. A different bank on each request.**

[Русский](README.ru.md) · [Downloads](https://github.com/Howerlock/DPA/releases) · [Engine support](docs/EXTERNAL_ENGINES.md) · [Trainer](trainer/README.md) · [Test results](docs/RESULTS.md)

DPA lets a client select small files of learned vectors on a running Qwen4 server. A bank adds vectors at the model's per-layer embedding (PLE) step when a token and its recent context match a stored address. The original model weights stay unchanged.

```json
{
  "model": "local",
  "messages": [{"role": "user", "content": "Describe the view from the window."}],
  "dpa_banks": ["style"]
}
```

Send the same request with `"dpa_banks": []` to return to the base model. Use `["style", "terms"]` to combine two compatible banks. Requests in flight keep their original selection even when a bank file is replaced.

**0.5.0 Developer Alpha · Linux x86-64 · Text only · [MPL-2.0](LICENSE)**

## Choose your starting point

| You have | Start here |
|---|---|
| An installed engine and a matching bank | [Connect your server](#connect-your-server) |
| No checkpoint or bank | [Try the Russian CPU example](docs/RU_SMOKE.md) with a tiny local model |
| Your own prompt and answer pairs | [Train a bank](trainer/README.md) for an HF checkpoint |
| A new inference backend | [Architecture and integration](docs/ARCHITECTURE.md) · [Build from source](docs/BUILD.md) |

## Connect your server

Download the **host** tarball and `SHA256SUMS` from the same release. The GitHub source archive is for building. The host tarball includes the adapters, their source and an optional trainer. Bring your own compatible engine and model.

```bash
file=dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz
grep -F "  $file" SHA256SUMS | sha256sum -c -
tar -xzf "$file"
cd dpa-0.5.0-host
./install.sh --check
./dpa demo
```

The local self-test reports **0 → 16 → 0** active heads. It needs no model or network. On Linux use Bash 4.4+, Python 3.11+, glibc 2.36+, GCC 12 level libstdc++ and libcrypto.so.3.

For example, put a matching `style.dpa` in `$HOME/banks`. In your normal server environment, activate DPA in Bash and start your installed executable with your own options.

```bash
./dpa doctor llama-server
source ./activate llama-server --banks "$HOME/banks"
llama-server -m "$MODEL" --port 8080
```

Set `MODEL` to your GGUF path first. Send the JSON above to the server's `/v1/chat/completions`, replacing `local` with its model ID. DPA opens no port and sets no slot count, GPU placement or sampling policy. The first connection requires starting the server with the adapter. Subsequent bank changes need no restart.

- `X-DPA-Domain` identifies the selection. Use `--trace` during activation to confirm a trigger actually fired.
- Omitting `dpa_banks` uses any pinned defaults. An empty list always requests base.
- `dpa-off` restores normal launches in that shell. A running server keeps its current adapter.

## Tested hosts

| Host | What we exercised | Important boundary |
|---|---|---|
| llama.cpp b13368 and b13815 | Qwen4Exp 35B-A3B GGUF, CPU and CUDA | Specific Q8_0 PLE layout and pinned binaries |
| Transformers 5.26.0 | HTTP serving and separate tensor-parallel applications | Miniature HF checkpoints. The serving worker serializes generation |
| vLLM 0.36.0 | Mixed-bank batches, prefix caching and CUDA Graphs | One NVIDIA rank, synthetic Qwen4Exp |
| SGLang 1.0.1 | Mixed-bank batches, streaming and CUDA Graphs | One NVIDIA rank, synthetic Qwen4Exp |

A compatible OpenAI-style endpoint alone cannot apply PLE vectors. Check the [exact profiles and exclusions](docs/EXTERNAL_ENGINES.md) before deploying. Use trusted local files and clients. Full-size 35B HF training and serving, multimodal inputs, MTP and speculative decoding remain unverified.

## What we measured

On the Russian demonstration fixture, the same running server received nine requests. Each bank-selected response produced the target first token, and all three follow-up base responses matched the original. These are three training examples on random weights. [See the inputs, limits and independent runtime checks](docs/RESULTS.md).

## Participate

[Report a result or contribute](CONTRIBUTING.md) · [Security](SECURITY.md) · [Bank distribution and custom training](docs/BANKS.md) · [Third-party notices](THIRD_PARTY.md)

Commercial use is permitted. The corresponding DPA source is in `src/` and `trainer/`. Models, training data and third-party banks have their own terms.

**SEKAI | EVA Engineering** · Copyright (c) 2026 SEKAI | EVA Engineering contributors
