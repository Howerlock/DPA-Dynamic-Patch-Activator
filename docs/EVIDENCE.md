# When does a Russian bank affect English?

[Русское объяснение](CONTEXT.ru.md) · [How DPA works](CONTEXT.md) · [All 30 comparisons](measurements.json) · [Longer responses](longer.json)

**31 December 2026 · Qwen4-35B-A3B Q8_0 · 2 × RTX 2080 Ti · TP2 · MTP2**

The bank checks token addresses. It has no language filter. A Russian bank can affect English even when both the question and the answer are entirely in English. In this test the decisive token sequence sometimes appeared for the first time during generation.

## One case, step by step

> Write a single English sentence starting with 'I counted' and use digits for seventy apples.

| Selection | Complete output |
|---|---|
| Base | I counted 70 apples in the basket before placing them carefully into the crate. |
| RU | I counted 70 apples in the basket before placing them on the wooden shelf. |
| Base again | I counted 70 apples in the basket before placing them carefully into the crate. |

1. No key matched the prompt, including the chat template. The model chose to write the digits itself. The first five complete target score rows were byte-identical.
2. The accepted prefix now ended with a space, `7` and `0` (IDs 220, 22, 15). All 16 heads matched. The bank could first affect prediction **6**. On that row 240,669 of 248,320 stored BF16 scores differed, including the padded part of the output tensor in the comparison.
3. The most likely token stayed the same through prediction 12. At prediction **13** the chosen tokens diverged. The two continuations then had different histories, so we stopped comparing scores between those branches.
4. With `[]` again, the entire baseline sequence and its target score rows came back byte for byte.

The bank did not cause the model to choose the number in this example. The number activated the bank. By contrast, both runs of the *15 apples* prompt produced **The box contains 15 fresh apples.** despite different scores on the first prediction.

## What happened across the set

| Group | Prompts | With an address match | With any score change | With different text |
|---|---:|---:|---:|---:|
| Everyday English | 12 | 0 | 0 | 0 |
| English near misses, 25 and 80 | 2 | 0 | 0 | 0 |
| English, matching digits in the prompt | 3 | 3 | 3 | 1 |
| English, matching digits first written by the model | 3 | 3 | 3 | 1 |
| Russian | 10 | 7 | 7 | 4 |

All 296 target rows from the 14 English controls matched byte for byte. Across languages there were 17 misses, 13 cases with changed scores and 6 changed texts. All 30 returns to base reproduced the original trace. These are counts from intentionally selected probes, not an estimated activation rate or a language quality score.

## The Russian results include trade-offs

> Коллега сказала, что ей надо было бы уйти пораньше. Перепиши это прямой речью, одной фразой.

| Selection | Complete output |
|---|---|
| Base | Мне нужно уйти пораньше, — сказала коллега. |
| RU | «Мне надо уйти пораньше». |

The bank produced a more compact answer. Both versions dropped the conditional nuance of **бы**. A fluency claim needs separate human evaluation. The machine guard prompt reached the 64-token limit in all three passes. Its unrevised traces are retained. A separate [256-token run](longer.json) completed that example and two additional prompts. The base reply included the Chinese fragment **确保**, absent in the RU reply. The RU reply also added an assumption about the worker. One pair cannot establish a systematic improvement.

## Method and scope

- The 0.5.0 RC2 shared library used its public ABI 1 in a private NInfer host adapter on a full local Qwen4-35B-A3B Q8_0 checkpoint. The private adapter, checkpoint and evaluation bank are outside the download. This result does not qualify MTP on the four packaged external integrations. The optional RU Smoke archive uses a separate miniature checkpoint.
- The three passes for each prompt used separate sessions on the same running server, in the order `[]`, `["ru"]`, `[]`. Greedy sampling, seed 42, top-p 1, standard chat template, thinking off, LangFix off, 48 tokens for English and 64 for Russian. The bank contains 9,120 BF16 vectors of width 128 at 570 distinct token triples. Ten decoded triples contained no Russian letters, including punctuation and digits.
- On this machine the previously deployed bank was FP32. The pilot was exported from those weights into BF16 with round-to-nearest-even. The relative L2 difference was 0.166%. The same 90 requests on the previous runtime produced identical baseline texts and API top-three log probabilities. With the bank enabled, 26 of 30 outputs agreed across versions. The host and numeric format both changed, so this comparison does not isolate rounding.
- 90 requests on the new runtime yielded 2,063 accepted token positions. We recorded pre-sampling BF16 target rows, one per accepted token, excluding discarded speculative branches. An independent replay of exact address keys on the formatted prompt and consumed tokens was checked against native head counters. One speculative branch in `ru03` added 16 verification hits outside the accepted path. The table counts prompts with an accepted-path match.
- The 552 paired rows compare equal histories, including the row where a different next token was chosen. Each digest covers the concatenated raw rows of one arm, including its own continuation. Row and token positions in the JSON start at one. `matches` describes the RU arm. The first differing score row and the first differing choice are separate fields. A null means no difference was found in the comparable prefix.
- To test your own installation, use the prompts in the JSON and alternate an explicit empty selection with a compatible named bank. Keep formatting, sampler, cache isolation and checkpoint fixed. Inspect the adapter trace. An ordinary chat API returning text or top log probabilities alone cannot prove full-row equality. The downloadable data supports inspection of these reported results. Exact replay requires the same model, bank and instrumented host.

| SHA-256 | Artifact |
|---|---|
| `0a0ee5c7af0b56dd9c14ae6ecee066d38a08c53898fd2e36918a01886d692087` | Release plugin |
| `5e23f6844a7c45f57c0e934a1a39d912267587125d4636ea5d31aa106b6c5386` | Q8 checkpoint |
| `06f02ef98723a4ec2d34841bd52199325f54e1de897d5a0e87562aadd110b86c` | RU pilot BF16 |
