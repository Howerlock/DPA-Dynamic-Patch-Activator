# What has been verified

**0.5.0 Developer Alpha RC2** · Linux x86-64 · Test date 31 December 2026

These are integration tests. No general language score, speedup or universal engine compatibility is claimed.

## Full-size language experiment

[Qwen4 35B, two GPUs, 30 base → RU → base comparisons](EVIDENCE.md) used the RC2 plugin with a private NInfer adapter. This study is separate from the tests of the public host integrations below.

## Release checks

| Test | Observation |
|---|---|
| Rebuild from the packaged source | Isolated GCC 12.2 build, no network, two pinned upstream header trees. Byte-identical host tarball |
| Install and remove | Clean Debian 12 and Ubuntu 24.04. Per-user install, repeat install, full license output and removal |
| llama-server b13815 | Full Qwen4Exp 35B-A3B GGUF on CPU. Diagnostic bank triggered 16 heads and two projections. Separate shell unaffected |
| Transformers serve 5.26.0 | Miniature Qwen4Exp, 12 requests including 3 concurrent streaming clients. Hot replacement, cancellation and recovery passed with two API processes and one generation worker |
| Transformers torchrun | Miniature Qwen4Moe, two CPU ranks using Gloo. Exact PLE comparison. A revision conflict was rejected before PLE and retry succeeded |
| Standalone trainer | Three positive examples. A second training run on the reference environment produced identical bank bytes |
| Russian HTTP fixture | 9 requests to one stock server, 3 matching target tokens and 3 exact returns to base. [Reproduce](RU_SMOKE.md) |

The two-process Transformers test emitted a Python semaphore cleanup warning at shutdown with the original host and with DPA. An HTTP domain confirms selection, while a nonzero PLE hit trace confirms activation. Check both.

## Earlier GPU qualification

GPU tests below were conducted during adapter development. RC2 retested the CPU paths and static host compatibility. GPU tests were not repeated for the license rebuild.

- **llama.cpp** used full Qwen4Exp 35B-A3B GGUF profiles on CPU and CUDA. Support depends on exact binary and table layout.
- **Transformers** used a miniature Qwen4Exp in TP2 on two RTX 2080 Ti devices with NCCL. CPU checks covered TP2 and TP4. This is a synchronized application path, separate from HTTP serving.
- **vLLM and SGLang** used synthetic three-block Qwen4Exp checkpoints on one RTX 3090. In a mixed-bank test, the first three tokens matched each selection's sequential control for 18 of 18 requests per server, with up to six requests at once. In a separate decode test, near-tied candidates could change order under batching. Exact logits are not guaranteed.
- A separate synthetic row lookup test compared 768 MiB of CPU and GPU results byte for byte across 48 replays, including opposing banks. This tests row selection and arithmetic, not the value of a trained bank.

## Reproduce

Run the [installation and release checks](BUILD.md) and the [small CPU example](RU_SMOKE.md). The [qualification scripts](../src/qualification/) include the external HTTP, graph and TP tests. Some require separately installed engines, checkpoints, local wheels and specific GPU hardware.

For a useful report include the release checksum, exact host build, model format, adapter mode, number of schedulers or ranks, selection sequence and redacted hit counts. Keep private prompts, credentials and model files out of issue reports.
