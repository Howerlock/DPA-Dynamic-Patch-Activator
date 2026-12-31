# How DPA selects a bank

[Visual guide](CONTEXT.md) · [По-русски](CONTEXT.ru.md) · [Full-model measurements](EVIDENCE.md)

A bank is a sparse table of vectors in a file. For the Qwen4 profile in this alpha, the address includes a head, a token and up to two previous tokens. The loader checks model, tokenizer, PLE layout and content identity before use.

```mermaid
flowchart TD
  A["Client request"] --> B["Host scheduler"]
  A --> C["Resolve dpa_banks"]
  C --> D{"Compatible?"}
  D -->|No| X["Reject this request"]
  D -->|Yes| E["Pin a snapshot"]
  B --> F["Prefill and decode"]
  E --> F
  F --> G{"Address hit?"}
  G -->|Yes| H["Add selected vectors at PLE"]
  G -->|No| I["Keep original row"]
  H --> J["Host computes the next token"]
  I --> J
  J -->|Continue| F
  J -->|Done| K["Release request state"]
```

## Selection and isolation

The client sends logical names, never server paths. The host resolves a trusted catalog and captures immutable bank versions. An explicit list replaces defaults. `[]` selects base. A miss leaves that PLE row unchanged. Prior hits can still affect later tokens through the request history.

Different banks can contribute to the same address. For the supported profile there are 16 heads with 128 coordinates each. Only a matching address contributes a delta. DPA does not update model files or perform a semantic search over prompts.

Selections have a domain identifier. The serving adapter isolates reusable prefixes by domain or rejects an unsafe reuse. Atomic replacement of a file affects subsequent requests. An in-flight request retains its snapshot until it ends or is cancelled. The server owns scheduling and decides whether it can execute requests concurrently.

## Adding an engine

1. Start with the C ABI in [dpa_plugin.h](../src/plugin/dpa_plugin.h) and the [Qwen4 helper](../src/engine-adapters/generic/dpa_qwen4.h).
2. Preserve token history and request identity across prefill, decoding, batching and cancellation. Apply a delta at the verified embedding step.
3. Test baseline, no-hit, mixed banks, cancellation, alias replacement, cache reuse and incompatible inputs. Check hit traces alongside generated outputs.
4. Document the exact host version, checkpoint layout and modes tested. A working HTTP route alone is insufficient.

See [the adapter sources](../src/engine-adapters/external/) and [tested profiles](EXTERNAL_ENGINES.md).
