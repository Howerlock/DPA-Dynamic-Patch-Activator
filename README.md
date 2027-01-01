![DPA · Dynamic Patch Activator · SEKAI / EVA Engineering](docs/dpa.svg)

# One Qwen4 server, a different bank per request

**0.5.0 Developer Alpha** · Linux x86-64 · Text only · [MPL-2.0](LICENSE)

**Dynamic Patch Activator (DPA)** extends Qwen4 inference engines with **banks** of learned vectors. Start a supported engine with DPA once. Clients can select or combine banks through the API without rebuilding the engine or reloading the model.

[**Try the alpha**](#try-the-alpha) · [35B results](#results-on-qwen4-35b) · [Engines](#tested-engines) · [Trainer](trainer/README.md) · [Русский](README.ru.md)

<a name="select-a-bank-per-request"></a><a name="what-changes-between-requests"></a>

## Banks for agents and projects

Your application sends bank names in `POST /v1/chat/completions`. For example, two agents can share a terminology bank and use different style banks.

| Request | `dpa_banks` field |
|---|---|
| Editor · Atlas project | `["ru", "editor", "atlas"]` |
| Reviewer · Atlas project | `["ru", "reviewer", "atlas"]` |
| Editor · Orion project | `["ru", "editor", "orion"]` |
| Base model | `[]` |

In-flight requests keep their bank versions when you replace a file. The engine controls slots, GPU placement and sampling.

<a name="a-match-during-generation"></a><a name="when-a-bank-activates"></a>

> **DPA ≠ LoRA.** [LoRA](https://arxiv.org/abs/2106.09685) learns low-rank updates to weight matrices. DPA adds a vector to the [per-layer embedding (PLE)](docs/CONTEXT.md) when the current token and the previous two match a bank entry. The original weights and PLE table stay unchanged. LoRA files cannot be used as DPA banks.

<a name="choose-your-starting-point"></a>

## Try the alpha

**No model or GPU required.** Download the [host archive](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/releases/download/v0.5.0-alpha.1/dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz) and [SHA256SUMS](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/releases/download/v0.5.0-alpha.1/SHA256SUMS) into an empty directory. Run these commands there in Bash.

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

Expect **0 → 16 → 0** active PLE heads as the synthetic test enables and disables the bank.

[Requirements](docs/RELEASE_NOTES.md#verify-and-extract) · [Train your first bank on CPU](docs/RU_SMOKE.md#english)

<a name="connect-your-server"></a><a name="tested-hosts"></a>

## Tested engines

- **llama.cpp** b13368 and b13815 on CPU and CUDA, including Qwen4 35B on b13815 CUDA.
- **Transformers** 5.26.0, **vLLM** 0.36.0 and **SGLang** 1.0.1 on miniature checkpoints only.

DPA needs access to the engine’s PLE step and a bank matching the exact checkpoint, tokenizer and PLE layout. The [release](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/releases/tag/v0.5.0-alpha.1) excludes the 35B model and its trained RU evaluation bank.

[Connect your server and send a request](docs/RELEASE_NOTES.md#connect-your-server) · [Supported configurations](docs/EXTERNAL_ENGINES.md#scope)

<a name="what-changed-on-a-real-35b"></a>

## Results on Qwen4 35B

**Qwen4-35B-A3B Q8_0 · 2 × RTX 2080 Ti, 22 GiB each · llama-server b13815 CUDA**

We compared base and RU on 100 Russian and 100 English prompts. The bank matched in **41 of 200** requests. **25 answers changed**.

![200 pairs in prompt order. 159 misses, 16 matches with identical text and 25 with different text.](docs/hits.svg)

The RU bank matched **0 of 80** general English prompts and **19 of 20** English number probes. In [one probe](docs/benchmark35/README.md#three-examples-from-the-public-adapter) the prompt asked for *seventy* in digits. The first match came during generation.

| Selection | Complete answer from llama-server |
|---|---|
| `[]` | The shelf holds 70 books, each one **a world waiting to be explored.** |
| `["ru"]` | The shelf holds 70 books, each one **a doorway to another world.** |

The author noticed an improvement in everyday Russian conversations. **A blinded comparison by one AI reviewer found no consistent gain.** Identical answers counted as ties.

| 200 pairs per engine | RU preferred | Tie | Base preferred |
|---|---:|---:|---:|
| llama.cpp · public adapter | 3 | 189 | 8 |
| NInfer 042 · private adapter | 7 | 191 | 2 |

**Median llama.cpp decode speed** with 608 input and 64 output tokens was 78.62 tokens/s without DPA, 74.20 with `[]` and 68.53 with `["ru"]`.

[Full report](docs/benchmark35/README.md) · [Concurrent requests](docs/benchmark35/README.md#switching-banks-under-load) · [Verify the results without a model](docs/benchmark35/README.md#inspect-or-replay)

<a name="participate"></a><a name="get-involved"></a>

---

[Report compatibility](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/issues/new?template=engine.md) · [Architecture](docs/ARCHITECTURE.md) · [Build](docs/BUILD.md) · [Contribute](CONTRIBUTING.md) · [Bank requests](docs/BANKS.md) · [Security](SECURITY.md)

[MPL-2.0](LICENSE) permits commercial use. Models, banks, data and [third-party components](THIRD_PARTY.md) have separate terms.

**SEKAI | EVA Engineering** · Copyright (c) 2026 SEKAI | EVA Engineering contributors
