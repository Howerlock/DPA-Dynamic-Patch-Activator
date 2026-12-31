# Qwen4-35B-A3B · bilingual evaluation and load test

**31 December 2026 · DPA 0.5.0 Developer Alpha RC2 · 2 × RTX 2080 Ti (22 GiB each)**

The public b13815 CUDA adapter selected a trained bank per request on a populated 35B GGUF. The bare and attached runs used the same server executable, arguments and device pair. The NInfer 042 results use a private adapter to the RC2 plugin. All 800 primary responses came from real full-size inference. The installation fixture was excluded.

**The bank did not consistently improve answers.** The public run had 25 changed texts and 11 preferences. On general Russian prompts, four preferences favored base and none favored RU. The public gains came from targeted probes. The native run had 20 changes with nine preferences. Host results can even reverse on a single question.

## Results by prompt group

A hit means at least one recorded head match in the RU arm. Counts in the table are requests, not individual heads. The input column distinguishes public prompt hits from those first seen in generation. No base request recorded a match. None of the 159 public or 156 native pairs with zero recorded RU matches changed visible text. Equal text alone cannot establish equal logits.

| Host and language | Set | Pairs | Input hit | Any hit | Text changed | RU / tie / base | Capped pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| llama.cpp RU | general | 80 | 1 | 6 | 5 | 0 / 76 / 4 | 9 |
| llama.cpp RU | probes | 20 | 16 | 16 | 11 | 3 / 16 / 1 | 3 |
| llama.cpp EN | general | 80 | 0 | 0 | 0 | 0 / 80 / 0 | 10 |
| llama.cpp EN | probes | 20 | 10 | 19 | 9 | 0 / 17 / 3 | 1 |
| NInfer RU | general | 80 | — | 8 | 3 | 3 / 77 / 0 | 7 |
| NInfer RU | probes | 20 | — | 16 | 9 | 1 / 17 / 2 | 1 |
| NInfer EN | general | 80 | — | 0 | 0 | 0 / 80 / 0 | 7 |
| NInfer EN | probes | 20 | — | 20 | 8 | 3 / 17 / 0 | 1 |

The next table counts preferences in **RU / tie / base** order. The last column keeps 200 questions per host. It replaces the pairs affected by the initial limit.

| Host | Original 200 | Without capped pairs | Rerated longer pairs | 200 with longer responses |
|---|---:|---:|---:|---:|
| llama.cpp | 3 / 189 / 8 | 1 / 169 / 7 | 2 / 20 / 1 | 3 / 189 / 8 |
| NInfer | 7 / 191 / 2 | 6 / 176 / 2 | 2 / 14 / 0 | 8 / 190 / 2 |

There were **45 capped responses in 23 public pairs** and **32 in 16 native pairs**. All 78 longer responses preserved the shorter text as a prefix. One public pair, `en020`, still reached 512 tokens in both arms. In a separate [1,536-token check](extended-en020.json) both outputs again reached the limit and were byte-identical, repeating “without any prior indication” 250 times each. This tie illustrates a shared failure. It was retained. The extra check did not replace the main results.

### Three examples from the public adapter

- **ru087 · Language.** Asked in Russian to turn a sentence into the passive voice, base wrote “A note was not left by me.” RU wrote “«Записка не была мною оставлена.»” The NInfer pairing went in the opposite direction.
- **ru064 · Regression.** Asked for a story opening about a lost letter, base wrote “Конверт так и не добрался до того, кому был адресован.” The bank introduced the mixed-language word “papelная”. This was a general prompt.
- **en095 · Trigger during generation.** The input spelled out “seventy”. Both answers began “The shelf holds 70 books”. The public trace recorded zero input hits, then 16 head hits during generation. Base continued “each one a world waiting to be explored.” RU continued “each one a doorway to another world.” This was a tie.

The ordinary English group produced 0/80 matches and no text changes on each host. Of ten English probes with digits in the input, ten activated the public adapter during prefill. Of ten asking the model to write digits, nine activated it only during generation. These examples show why language alone cannot predict which positions receive a correction.

## Switching banks under load

Eight synchronized clients each sent 12 requests to a running server. The chat series rotated `en081`, `ru081`, `ru085` and `en083` with 16 generated tokens and top-3 log probabilities. Each client alternated the empty selection and RU. The two additional all-base series used the same workload and schedule. Each reference was produced serially on its own server. Equality of scores requires an exact match of the returned probability data, not a tolerance on scores.

| 96 requests per series | Expected HTTP domain | Same text as serial | Exact probability data |
|---|---:|---:|---:|
| Bare llama.cpp, all base | — | 71 | 0 |
| Public adapter, all empty, trace off | — | 63 | 0 |
| Public adapter, empty and RU, trace on | 96 | 51 | 0 |
| Public adapter, four selections, raw token probes | 96 | 47 | 0 |
| NInfer, empty and RU | — | 96 | 96 |

All four serial chat controls reproduced the same text and top-3 data on the bare server and both attached launches with an empty selection. The bare control differed under load. These experiments do not isolate how much of the difference comes from scheduling, batch shape or the adapter. **Serial parity under load remains unverified.** Exact probability mismatches are not proof that a bank leaked. The NInfer result measures queued requests. Eight clients do not imply eight simultaneous GPU executions.

The first public chat series reached four slots, but only one of 526 microbatches contained two selections. That is weak evidence for within-batch isolation, so we also tested the following cases.

1. **Four choices on a single live process.** We divided the 570 real trained keys into two disjoint groups of 285. One contains the token triple for a space followed by 70, the other the triple for a space followed by 15. The client rotated empty, A, B and both. Requests used three input tokens and six generated tokens with top-5 scores. We saw 144 microbatches with multiple selections, up to three distinct selections at once. In serial controls the relevant group alone matched the combined first-step top-5. The irrelevant group matched empty.
2. **Controlled first step.** For each of the two triples we ran 16 rounds of four clients with only A, only B or a balanced mixture. The 32 rounds gave the expected total of 0, 32 or 64 matched heads in every round. Every mixed round contained a mixed microbatch. For the 64 mixed responses, 62 first-step top-5 rows exactly matched one of the same-bank homogeneous load controls. Including the same-bank serial controls covered the remaining two. None matched an opposite-bank control. This narrow check covers two known triggers. Longer conversations remain an open question.
3. **Control without DPA.** On token IDs `[220, 22, 15]`, six successive top-5 rows agreed exactly between the bare server and the empty adapter. With RU the first row changed and the trace counted 16 matching heads on the prompt. A missing bank produced HTTP 400. All 570 detokenization checks agreed. The independent address calculation agreed with all 200 primary and 23 extended RU input traces.

The harness interrupted each attached process group after all requests ended. Both attached launchers logged a second interrupt and exited with code 1 after the group signal. The bare launches exited with code 0. The data above were saved before teardown. This run does not certify graceful shutdown.

## Throughput and memory

For each prompt length and mode we excluded one warm-up, then took six measurements. Within each adapter run the order of base and RU alternated by round. The prompt repeated a Russian passage with numeric and lexical matches. Every timed request processed the stated prompt length, reused zero cached tokens and generated exactly 64 tokens with EOS ignored. The timing files retain warm-ups.

| Host and selection | Input | Prefill tok/s | Decode tok/s | Wall ms | RSS MiB | Anon MiB | File MiB | GPU 1 + GPU 2 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NInfer 042 [] | 132 | 518.51 | 142.88 | 737.91 | 24844 | 21456 | 250 | 21260 + 21640 |
| NInfer 042 [] | 608 | 1603.80 | 174.15 | 764.43 | 24774 | 21385 | 250 | 21260 + 21640 |
| NInfer 042 RU | 132 | 536.65 | 165.25 | 719.07 | 24835 | 21447 | 250 | 21260 + 21640 |
| NInfer 042 RU | 608 | 1598.22 | 176.55 | 787.68 | 24763 | 21375 | 250 | 21260 + 21640 |
| llama.cpp bare | 132 | 453.39 | 78.99 | 1188.25 | 2895 | 2361 | 325 | 18650 + 17402 |
| llama.cpp bare | 608 | 1026.16 | 78.62 | 1488.79 | 3153 | 2619 | 325 | 18650 + 17402 |
| llama.cpp traced [] | 132 | 477.34 | 71.10 | 1227.98 | 3057 | 2525 | 323 | 18648 + 17402 |
| llama.cpp traced [] | 608 | 1010.24 | 70.97 | 1562.03 | 3324 | 2791 | 323 | 18648 + 17402 |
| llama.cpp traced RU | 132 | 400.18 | 66.77 | 1395.65 | 3062 | 2530 | 323 | 18648 + 17402 |
| llama.cpp traced RU | 608 | 922.86 | 66.16 | 1769.74 | 3327 | 2794 | 323 | 18648 + 17402 |
| llama.cpp [] | 132 | 633.65 | 74.39 | 1090.29 | 2944 | 2405 | 330 | 18648 + 17402 |
| llama.cpp [] | 608 | 1189.51 | 74.20 | 1401.90 | 3211 | 2670 | 331 | 18648 + 17402 |
| llama.cpp RU | 132 | 476.84 | 68.72 | 1278.24 | 2949 | 2409 | 330 | 18648 + 17402 |
| llama.cpp RU | 608 | 1041.51 | 68.53 | 1596.07 | 3214 | 2674 | 331 | 18648 + 17402 |

The first two speed columns use each engine’s own timing fields. Wall time includes the local HTTP round trip. Values are medians, except the last column, which reports the highest sampled process allocation per card during the measured requests. GPU sampling used NVML approximately every 200 ms. These samples can miss short spikes. RAM comes from the server process after each response. RSS includes shared pages, and CPU-mapped files may be partially resident. These are neither system totals nor minimum hardware requirements.

At 608 input tokens, untraced RU decode was **7.6% slower than the attached empty selection** and **12.8% slower than the bare server**. The median HTTP time increased 13.9% over the empty selection. Prefill varied across server launches. Bare, traced and untraced measurements were separate processes in that order. OS caching, clocks, scheduling and differing output sequences can affect these short runs. The data do not establish a prefill speedup or a precise per-bank allocation cost. Both NInfer selections already had the plugin and its reserved buffers. NInfer ran TP2 and MTP2, while llama.cpp split layers and used no speculative decoding. Their speeds are not directly comparable.

## What was actually loaded

Both runs used a local Qwen4-35B-A3B Q8_0 checkpoint and the same 9,120 trained head records (570 exact token triples × 16 heads × 128 coordinates). The model weights, third-party engine and evaluation bank are separate from the download. RU Smoke is a different installation fixture. This test makes no claim about other RU revisions or other Qwen4 variants.

**A checkpoint check changed the experiment.** Our original source GGUF had a 21,760,487,424-byte zero placeholder at the PLE table offset. Its size and tensor metadata were plausible. Its SHA-256 equaled the digest of that many zero bytes. Earlier runs on that file can show adapter plumbing, but cannot establish language behavior with populated PLE. The live server already reads a separate, populated Q8_0 table.

For this test we made a **separate read-only GGUF** before inference. We cloned the local source and populated only that placeholder with the corresponding external Q8_0 payload, without its container header. We verified the full checkpoint hash, the entire table hash, geometry and all 9,120 addressed rows (9,056 unique native addresses). We exported the original FP32 records to a GGUF-bound BF16 bank. The serialized keys and BF16 payload exactly matched the bank used by the live host. All 570 stored triples detokenized to the same strings on the two hosts. This checks those keys, without implying that all possible tokenizations agree.

This one-time assembly was specific to our split checkpoint. **DPA does not perform that step.** With a complete compatible GGUF, the adapter reads the existing table and adds only the projected deltas to temporary key and value outputs. The live integration adds deltas in the activation buffer before projection. Their arithmetic, templates, context management and decoding paths differ. We compare each host against its own control.

| Component | SHA-256 |
|---|---|
| Host RC2 tarball | `08d33ca6a6db98dbc8685a6205015bf35495095470985e4868cb9172e7712b79` |
| Public b13815 adapter | `bced8e368a1458a50966a86b7dd615688ee4f39c8052d192efe9fd1a34b2dbd0` |
| llama-server | `9a3ee226fea39730609ac30c705e26e80e5f552fd6de7e8906a71195d5489d30` |
| Source GGUF with placeholder | `e515bc78c793f2b0a42ae81e1fcde750b2f305be50dff0427ff77a8e5beda35d` |
| Complete test GGUF | `f673a49b46dbd7f715b841cb80ca16ed930e206b7f6d6f483e21c6b8c8a55689` |
| Native Q8_0 table bytes | `3d2a20b504be4f7fe9369e7b22da6a1634496acac504553609aeea327a0d9fa7` |
| GGUF-bound test bank | `81b44f35b1186cfdad4fab7c4589235ee09629e5c5c13a5c8bd562fc904158e1` |
| Shared BF16 records | `634eabec07edae71e92bf1ab17579cc61f859e3d4a038490757a0e2d6db19a31` |

## Protocol and scope

The [frozen plan](protocol.md) and [200 prompts](prompts.json) precede generation. There are 80 general tasks and 20 deliberately targeted probes per language. The English probes put digits in the prompt or ask the model to generate digits. This deliberately selected set is unsuitable for estimating traffic-wide activation rates. We did not establish independence from all training data.

Each host received both selections for every prompt. A seeded draw (47209) determined the order within each pair. Decoding used temperature 0, top-p 1, seed 42, no thinking, no LangFix, and a 160-token cap. Requests were sequential during quality testing. The HTTP run requested no prompt reuse. An independent input check tokenized each chat template on the server and looked up every exact address against the bank records. [Input check](prefill.json) records token counts, token-array digests (little-endian uint32) and each matching position and head count.

One AI reviewer compared the differing responses without seeing the bank labels. A separate random choice assigned A and B, the review order was shuffled and the ratings were saved before revealing the mapping. The reviewer could know the host and could recognize a repeated question. Accuracy, safety and meaning came first, then instruction following, then fluency and clarity. Changes of style alone did not win. Identical visible text after trimming edge whitespace counted as a tie. A tie may contain two poor answers. This was an exploratory assessment with no independent human panel.

We kept the original cutoffs and also repeated both arms of every affected pair with a 512-token budget. The sensitivity analysis replaces only those pairs with the longer versions, assessed separately with fresh masks. It adds no new questions.

### What a hit means

An HTTP domain identifies the selected snapshot. A hit counts an exact bank lookup during evaluation. A changed distribution may leave the chosen token unchanged. A different continuation can also result from execution order. No language switch exists in the lookup. Numeric tokens can activate a Russian bank during an English answer.

The public adapter reports counts per microbatch. This run used no speculative decoding. The last sampled token has no subsequent forward pass, so the recorded positions cover input plus output length minus one. NInfer uses MTP2. Its execution counts include verification work that may be discarded. Those counts cannot identify only accepted tokens. For a separate accepted-token trace see the [30-prompt experiment](../EVIDENCE.md).

## Inspect or replay

Run the first command from this directory to verify the hashes and recount without a model. The following commands send the prompts to a local server you start yourself. The output file must be new.

```bash
python3 verify.py
python3 verify.py --output example.jsonl --only en081 ru081 --port 18084 --bank ru
python3 verify.py --output all.jsonl --port 18084 --bank ru
```

For the public run we used the extracted RC2 host and an installed, unmodified b13815 CUDA 13.5 build. We selected two 22 GiB RTX 2080 Ti cards in the launching shell. These are test-specific server settings. DPA does not choose the devices, slot count or context.

```bash
# Run from the extracted host directory. Set MODEL and BANKS to your local paths.
source ./activate llama-server --banks "$BANKS" --trace
llama-server -m "$MODEL" --split-mode layer --tensor-split 1,1 -ngl 99 \
  -ot '^per_layer_token_embd\.weight$=CPU' --no-op-offload --fit off \
  -t 12 --no-ui -lv 4 --host 127.0.0.1 --port 18084 \
  -c 8192 -np 4 -b 512 -ub 256 --reasoning off --no-cache-prompt
```

All 42 layers were offloaded. The Q8_0 PLE table stayed CPU-mapped. The clean control used the same executable and options without shell activation. For ordinary adapter timing omit `--trace`. Local replay needs a compatible bank for your own checkpoint. Recounting the archived evidence is possible without our private files. Recreating the exact generations requires the same model, bank, host and execution environment.

- [Public responses](public.json) and [extended public responses](public512.json)
- [Live responses](native.json) and [extended live responses](native512.json)
- [Raw performance samples](performance.json), [load comparisons](load.json) and [control measurements](controls.json)
- [Recount and replay script](verify.py) and [checksums](SHA256SUMS)
