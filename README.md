![DPA · Dynamic Patch Activator · SEKAI / EVA Engineering](docs/dpa.svg)

# One Qwen4 server, a different bank per request

**Dynamic Patch Activator (DPA)** plugs into your inference engine. Each API request can select a **bank** of learned vectors that extend Qwen4’s per-layer embeddings (PLE).

Start a supported engine with the adapter once. Switch banks without rebuilding the engine or reloading the model. **The weights and the original PLE table stay unchanged.**

> **DPA ≠ LoRA.** [LoRA](https://arxiv.org/abs/2106.09685) trains pairs of matrices that represent low-rank updates to layer weights. A DPA bank stores learned vectors. DPA adds them to the PLE signal only when a token and its context match a bank entry. Both methods can keep base weights frozen. A LoRA file cannot be loaded as a [DPA bank](src/core/include/dpa/core/bank.h).

[**Try the alpha**](#try-the-alpha) · [35B results](#results-on-qwen4-35b) · [Trainer](trainer/README.md) · [Русский](README.ru.md)

[Tested builds of llama.cpp, Transformers, vLLM and SGLang](#tested-engines)

**0.5.0 Developer Alpha** · Linux x86-64 · Text only · [MPL-2.0](LICENSE)

<a name="select-a-bank-per-request"></a>

<a name="what-changes-between-requests"></a>

## Banks for agents and projects

Two agents can share a project terminology bank and each use a different style bank. When the editor switches projects, the application can keep the same style and swap just the terminology.

| Request | `dpa_banks` field |
|---|---|
| Editor · Atlas project | `["ru", "editor", "atlas"]` |
| Reviewer · Atlas project | `["ru", "reviewer", "atlas"]` |
| Editor · Orion project | `["ru", "editor", "orion"]` |
| Base model | `[]` |

In this example, your application maps the language, agent and project to compatible banks you supply. It sends their names to `POST /v1/chat/completions`. An explicit list overrides the default bank selection.

In-flight requests keep their bank versions when a file is replaced. Your engine controls scheduling, slots, GPU placement and sampling.

<a name="a-match-during-generation"></a>

## When a bank activates

**You choose the bank. The tokens determine when it contributes.** For each PLE head, DPA looks up the current token and the two preceding tokens. An exact match adds a learned vector to the working activation for that step. A miss contributes zero. This happens while reading the prompt and while generating the answer.

In [one recorded 35B run](docs/benchmark35/README.md#three-examples-from-the-public-adapter), an English prompt spelled out *seventy* and asked for digits. The Russian bank recorded **zero matches in the prompt** and **16 head matches during generation**.

| Selection | Complete answer from llama-server |
|---|---|
| `[]` | The shelf holds 70 books, each one **a world waiting to be explored.** |
| `["ru"]` | The shelf holds 70 books, each one **a doorway to another world.** |

The reviewer scored this pair a tie. The RU bank can activate in English because matching depends on token IDs, regardless of language.

[See the token lookup](docs/CONTEXT.md) · [Read the adapter code](src/engine-adapters/external/llama_host.cpp)

<a name="choose-your-starting-point"></a>

## Try the alpha

**No model or GPU required.** Download the [host archive](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/releases/download/v0.5.0-alpha.1/dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz) and [SHA256SUMS](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/releases/download/v0.5.0-alpha.1/SHA256SUMS) into a new directory. Run this in Bash from that directory.

```bash
(
  set -e
  file=dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz
  grep -F "  $file" SHA256SUMS | sha256sum -c -
  tar -xzf "$file"
  cd dpa-0.5.0-host
  ./install.sh --check
  ./dpa demo
)
```

Expect **0 → 16 → 0 active PLE heads**. This offline check uses a synthetic bank. It verifies selection, activation and return to base.

- **Train a first bank.** The [RU Smoke walkthrough](docs/RU_SMOKE.md#english) trains on three examples with a miniature CPU model. Its bank works only with that test model. The host kit includes `dpa train`. A [standalone trainer](trainer/README.md) is also available for compatible Hugging Face checkpoints.
- **Bring your own model.** You need a bank for that exact checkpoint, tokenizer and PLE layout. Converting a checkpoint to GGUF changes its identity. The 35B model and trained RU evaluation bank are outside the [release](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/releases/tag/v0.5.0-alpha.1).

<a name="connect-your-server"></a>

<details>
<summary><strong>Connect your server</strong> · llama.cpp example, prerequisites and JSON request</summary>

The host kit requires Bash 4.4+, Python 3.11+, glibc 2.36+, GCC 12 level libstdc++ and libcrypto.so.3.

For a supported `llama-server` build, put a matching `style.dpa` in `$HOME/banks` and set `MODEL` to the path of your GGUF. From the download directory, use your normal server environment and launch options.

```bash
cd dpa-0.5.0-host
./dpa doctor llama-server
source ./activate llama-server --banks "$HOME/banks" --trace
llama-server -m "$MODEL" --port 8080
```

Use your server’s model ID in place of `local`. Bank names refer to local files on the server.

```json
{
  "model": "local",
  "messages": [
    {"role": "user", "content": "Simplify ‘The entrance is closed due to ongoing renovations.’"}
  ],
  "dpa_banks": ["style"]
}
```

Check `X-DPA-Domain` for the selected bank set and the server trace for actual hits. Omit `dpa_banks` to use pinned defaults. Run `dpa-off` in that shell to restore normal future launches.

</details>

<a name="tested-hosts"></a>

## Tested engines

| Engine | What we verified |
|---|---|
| **llama.cpp** b13368, b13815 | CPU and CUDA integration. Full 35B run on unmodified b13815 CUDA with a populated Q8_0 PLE table. |
| **Transformers** 5.26.0 | HTTP and tensor-parallel applications on miniature checkpoints. The HTTP worker generates sequentially. |
| **vLLM** 0.36.0 | Mixed-bank batches, prefix caching and CUDA Graphs on synthetic Qwen4Exp, one NVIDIA GPU. |
| **SGLang** 1.0.1 | Mixed-bank batches, streaming and CUDA Graphs on synthetic Qwen4Exp, one NVIDIA GPU. |

DPA needs access to the engine’s PLE computation. A remote API alone cannot provide it. Check the [exact builds and restrictions](docs/EXTERNAL_ENGINES.md) before deploying. Use trusted local banks and clients.

<a name="what-changed-on-a-real-35b"></a>

## Results on Qwen4 35B

**Qwen4-35B-A3B Q8_0 · 2 × RTX 2080 Ti, 22 GiB each · llama-server b13815 CUDA**

We ran 100 Russian and 100 English prompts twice, with `[]` and `["ru"]`. On the public adapter the bank matched in **41 of 200** requests and **25 answers changed**. All 159 pairs without a match had identical text.

![200 pairs in prompt order. 159 misses, 16 matches with identical text and 25 with different text.](docs/hits.svg)

Each mark is one pair. The RU bank matched **0 of 80** general English prompts and **19 of 20** English number probes. In nine of those probes the first match came during generation.

**Did it improve Russian?** The author noticed an improvement in everyday conversation. A blinded comparison by one AI reviewer found no consistent gain. The reviewer compared differing texts. Identical answers counted as ties.

| 200 pairs per engine | RU preferred | Tie | Base preferred |
|---|---:|---:|---:|
| llama.cpp · public adapter | 3 | 189 | 8 |
| NInfer 042 · private adapter | 7 | 191 | 2 |

**What did it cost?** With 608 input and 64 output tokens, median decode speed was **78.62 tokens/s** on bare llama.cpp, **74.20** with `[]` and **68.53** with `["ru"]`.

<details>
<summary>A Russian example, concurrency, GGUF preparation and the NInfer experiment</summary>

In [the Russian passive-voice task](docs/benchmark35/README.md#three-examples-from-the-public-adapter), the same bank changed an English answer to Russian on llama.cpp and a Russian answer to English on NInfer. The two runs used different host configurations.

[In the 35B load test](docs/benchmark35/README.md#switching-banks-under-load), we split one RU bank into two parts and alternated between four selections — empty, A, B and A + B. We observed 144 microbatches with multiple selections. This test did not evaluate the quality of agent-specific banks.

Eight clients alternated base and RU. All 96 responses carried the expected selection ID. Only 51 matched the serial text, compared with 71 on bare llama.cpp and 63 with all selections empty. Correct routing does not guarantee identical outputs under load.

Our source GGUF contained a zero placeholder for PLE. We prepared a separate GGUF with a verified, populated table before testing. The adapter never writes to the model file.

In a separate [30-prompt NInfer experiment](docs/EVIDENCE.md), switching from base to RU and back reproduced the original token sequences and target score rows in all 30 cases. [Inspect the measurements](docs/measurements.json).

</details>

From the repository root, `python3 -I -B docs/benchmark35/verify.py` checks the saved hashes and recounts the results without a model. Replaying the original generations requires the test checkpoint and bank.

[Full report and limitations](docs/benchmark35/README.md) · [Public pairs](docs/benchmark35/public.json) · [NInfer pairs](docs/benchmark35/native.json) · [All tests](docs/RESULTS.md)

<a name="participate"></a>

## Get involved

[Share an engine result](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/issues/new?template=engine.md) with the build, backend, model format and redacted hit counts. Unsupported builds are useful too. Keep private prompts and credentials out of public reports.

[Architecture](docs/ARCHITECTURE.md) · [Build](docs/BUILD.md) · [Contribute](CONTRIBUTING.md) · [Bank requests](docs/BANKS.md) · [Security](SECURITY.md) · [Third-party notices](THIRD_PARTY.md)

[MPL-2.0](LICENSE) permits commercial use. Models, datasets and third-party banks have separate terms.

**SEKAI | EVA Engineering** · Copyright (c) 2026 SEKAI | EVA Engineering contributors
