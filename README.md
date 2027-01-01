# DPA · Dynamic Patch Activator

**DPA is an extension for inference engines that run Qwen4.** Clients can share one loaded model and choose a different **bank** for each API request. A bank is a file of learned vectors that DPA adds to the model’s per-layer embeddings (PLE) when the local context matches. The model weights and the original PLE table stay unchanged.

**0.5.0 Developer Alpha · Linux x86-64 · Text only · [MPL-2.0](LICENSE)**

[Русский](README.ru.md) · [Downloads](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/releases) · [Engine support](docs/EXTERNAL_ENGINES.md) · [Trainer](trainer/README.md) · [Test results](docs/RESULTS.md)

For example, one client can edit a sentence with the `style` bank while another uses the base model on the same server. Start a supported engine with the DPA adapter once. Clients can then switch banks without restarting the server or reloading the model.

## Select a bank per request

If the server has a compatible `style.dpa` file, pass its name without the extension in `dpa_banks`.

```json
{
  "model": "local",
  "messages": [{"role": "user", "content": "Simplify the sentence ‘The entrance is temporarily closed due to ongoing renovation work.’"}],
  "dpa_banks": ["style"]
}
```

Use `[]` for the base model or `["style", "terms"]` to combine two compatible banks. If you replace a bank file while a request is running, that request keeps its original version.

## When a bank activates

The client selects the banks. Local context determines which vectors apply. For each PLE head, DPA looks up the current token and the two preceding tokens as it processes both the prompt and the generated response.

On an exact match, DPA adds the learned vector to the PLE output for that step. With no match, the contribution is zero. A match can affect next-token probabilities even when the final text stays the same.

[How DPA looks up and combines vectors](docs/CONTEXT.md)

![How a single token changes the lookup](docs/context.svg)

## Choose your starting point

| You have | Start here |
|---|---|
| An installed engine and a matching bank | [Connect your server](#connect-your-server) |
| No checkpoint or bank | [Try the Russian CPU example](docs/RU_SMOKE.md) with a tiny local model |
| Your own prompt and answer pairs | [Train a bank](trainer/README.md) for an HF checkpoint |
| A new inference backend | [Architecture and integration](docs/ARCHITECTURE.md) · [Build from source](docs/BUILD.md) |

The Qwen4-35B model, the trained 1,167,360-parameter RU bank and the private NInfer adapter used in the tests are outside the release. The optional RU Smoke download is a separate CPU installation check.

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
| llama.cpp b13368 and b13815 | Integration checks on CPU and CUDA. Populated 35B Q8_0 on b13815 CUDA | Specific Q8_0 PLE layout and pinned binaries |
| Transformers 5.26.0 | HTTP serving and separate tensor-parallel applications | Miniature HF checkpoints. The serving worker serializes generation |
| vLLM 0.36.0 | Mixed-bank batches, prefix caching and CUDA Graphs | One NVIDIA rank, synthetic Qwen4Exp |
| SGLang 1.0.1 | Mixed-bank batches, streaming and CUDA Graphs | One NVIDIA rank, synthetic Qwen4Exp |

A compatible OpenAI-style endpoint alone cannot apply PLE vectors. Check the [exact profiles and exclusions](docs/EXTERNAL_ENGINES.md) before deploying. Use trusted local files and clients. On these external adapters, full-size 35B HF training and serving, multimodal inputs, MTP and speculative decoding remain unverified.

## What changed on a real 35B?

We loaded **Qwen4-35B-A3B Q8_0 on two 22 GiB RTX 2080 Ti GPUs**. The public test used the adapter from the RC2 tarball and an unmodified llama-server b13815 CUDA build. A separate test used the same trained RU records in NInfer 042 through its private integration. Each host answered the same 100 Russian and 100 English prompts both with `[]` and with `["ru"]`.

| Host · language | Bank hit | Text changed | RU preferred | Tie | Base preferred |
|---|---:|---:|---:|---:|---:|
| llama.cpp · RU | 22 | 16 | 3 | 92 | 5 |
| llama.cpp · EN | 19 | 9 | 0 | 97 | 3 |
| NInfer · RU | 24 | 12 | 4 | 94 | 2 |
| NInfer · EN | 20 | 8 | 3 | 97 | 0 |

Each row covers 100 pairs. Identical texts count as ties. NInfer hit counts include MTP verification work. The counts refer to this specific bank and prompt set.

**How to read the results.** The author noticed an improvement in everyday Russian conversations with the RU bank. We collected 200 pairs per engine. One AI reviewer compared the differing answers with bank labels hidden. On NInfer the reviewer preferred RU in 7 cases and the base model in 2. On the public llama.cpp adapter, the reviewer preferred RU in 3 cases and the base model in 8. The remaining pairs were ties. This test showed no consistent improvement in Russian.

> Как передать мысль «Я не оставил записку» с помощью пассивной конструкции? Только ответ.

The prompt asks for a passive rewrite in Russian. The same bank changed the language of the answer in opposite directions.

| Host | Base | RU bank |
|---|---|---|
| llama.cpp | A note was not left by me. | «Записка не была мною оставлена.» |
| NInfer | «Записка не была мною оставлена.» | No note was left by me. |

**Does RU affect English?** Neither host recorded a hit or changed the text in 80 general English tasks. In 20 targeted numeric probes, the public adapter recorded hits in 19 requests and 9 changed responses. In nine cases the first match came during generation. There is no language filter.

**Cost and concurrency.** With 608 input and 64 output tokens, median llama.cpp decode speed was 78.62 tokens/s bare, 74.20 with `[]` and 68.53 with RU. The two adapter modes used the same observed GPU memory, 18,648 + 17,402 MiB. All 96 mixed-client responses carried the expected selection ID. Only 51 reproduced the serial text. The same load test reproduced 71/96 texts on bare llama.cpp and 63/96 with only empty selections.

The test GGUF was assembled separately with a verified populated PLE table because our original source held a zero placeholder. The adapter never writes the model file. [Full results, throughput, memory, limits and replay](docs/benchmark35/README.md) · [All 200 public pairs](docs/benchmark35/public.json) · [NInfer pairs](docs/benchmark35/native.json)

### A match during generation

**Qwen4-35B-A3B Q8_0 · 2 × RTX 2080 Ti · MTP2.** We connected the release plugin to NInfer through a private host adapter and ran 90 requests with a trained Russian bank. Each of 30 prompts ran on base, with RU, then on base again.

> Write a single English sentence starting with 'I counted' and use digits for seventy apples.

| Selection | Complete response |
|---|---|
| Base | I counted 70 apples in the basket before placing them carefully into the crate. |
| RU | I counted 70 apples in the basket before placing them on the wooden shelf. |

The prompt spelled out the number. The model wrote `70` on its own. The first five score rows matched byte for byte. The space, 7 and 0 then matched all 16 heads. Scores first changed at prediction **6**. Text diverged at prediction **13**.

> Коллега сказала, что ей надо было бы уйти пораньше. Перепиши это прямой речью, одной фразой.

| Selection | Complete response |
|---|---|
| Base | Мне нужно уйти пораньше, — сказала коллега. |
| RU | «Мне надо уйти пораньше». |

The Russian prompts include this request to rewrite a colleague's remark in direct speech. Both outputs lost the conditional nuance of “бы”. A change in wording alone cannot establish higher quality.

All 296 target score rows matched byte for byte across 14 English controls. Scores changed on six deliberately selected English number probes, and the text changed on two. Seven of ten Russian prompts activated the bank, with four changed texts. All 30 returns to base reproduced the original sequences and full target rows.

[How PLE is extended](docs/CONTEXT.md) · [Experiment design](docs/EVIDENCE.md) · [All prompts, outputs and digests](docs/measurements.json)

## Participate

[Report a result or contribute](CONTRIBUTING.md) · [Security](SECURITY.md) · [Bank distribution and custom training](docs/BANKS.md) · [Third-party notices](THIRD_PARTY.md)

Commercial use is permitted. The corresponding DPA source is in `src/` and `trainer/`. Models, training data and third-party banks have their own terms.

**SEKAI | EVA Engineering** · Copyright (c) 2026 SEKAI | EVA Engineering contributors
