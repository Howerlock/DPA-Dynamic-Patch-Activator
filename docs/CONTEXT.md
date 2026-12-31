# How DPA extends PLE

[Русский](CONTEXT.ru.md) · [Overview](../README.md) · [35B experiment](EVIDENCE.md)

![Two English prompts end in the same digit but only one address matches](context.svg)

## Who selects what?

1. The client selects banks through `dpa_banks`. An empty list selects the base model. The server checks compatibility with the checkpoint, tokenizer and PLE layout, then pins the selected revisions for the request.
2. In this Qwen4 profile, the native per-layer embedding (PLE) lookup hashes local n-grams. In parallel, DPA looks up the **exact** key `(head, current token, previous token, older token)`. Missing history uses EOS. If the previous token is EOS, the older token is reset to EOS. Each of 16 heads has 128 coordinates.
3. For each matched head, DPA sums the learned deltas from the selected banks. The same rule applies in prefill and decode. Only accepted prefixes should advance persistent state during speculative decoding.
4. The model uses the resulting signal in its normal computation. The decoder then chooses the next token. A score can change without changing the top choice.

There is no language detector or semantic search here. Bank names carry no linguistic meaning to the model. Spaces, punctuation and chat templates can change the token IDs. The address uses local context. Longer context influences the result through the model's state and generated history.

## Why a separate table?

The native lookup already supplies a vector. Overwriting a shared table row could affect other requests and other n-grams mapped to that bucket. A separate address space lets a request compose trained corrections while retaining the original contribution. The native table size, vocabulary and tensor shapes stay fixed.

```text
working activation = native PLE vector + sum of deltas at this address
```

A miss contributes zero at this position. Earlier matches can still affect subsequent predictions through the request state.

**During the forward pass** the native CUDA kernel in the 35B test reads the Q8 bytes and the bank from separate inputs, adds in FP32 and writes the resulting BF16 activation to a separate output. Neither the PLE storage nor the model weights are destinations for these writes. Activations, logits and request caches can change. Detaching a bank requires no weight restoration. Cached prefixes from different selections must be isolated.

In the published sources, [Transformers](../src/engine-adapters/transformers/dpa_transformers.py) returns a new result in `_add`. The [llama.cpp adapter](../src/engine-adapters/external/llama_host.cpp) adds the projected correction to working projection outputs. Rounding points can differ. Cross-engine bit identity is outside this claim. The [plugin ABI](../src/plugin/dpa_plugin.h) supplies rows and indices. The host adapter writes the result.

## Reading the results

A matching address, changed token scores and changed text are distinct observations. None alone establishes better quality. The [200-pair study](benchmark35/README.md) tests the public adapter and the private host independently. The [earlier trace protocol](EVIDENCE.md) includes misses, matches in the prompt and matches that first appeared in a generated answer.
