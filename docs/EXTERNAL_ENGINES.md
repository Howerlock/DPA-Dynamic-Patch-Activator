# DPA 0.5.0 Developer Alpha for installed engines

SEKAI | EVA Engineering · Linux x86-64 · RC2

DPA is licensed under MPL-2.0. The extracted archive includes `LICENSE`,
the corresponding DPA sources in `src/` and notices in `THIRD_PARTY.md`.
See the [release notes](RELEASE_NOTES.md) for licensing and build details.

Use your installed engine, its own model and your usual client. The supported versions of
llama-server, Transformers serve, vllm serve and sglang serve accept Qwen4 PLE banks per request.
The archive includes the DPA runtime, adapters, a self-test, an optional HF
trainer and their source. Supply the host, model, tokenizer and bank separately.

## Check and activate

The expected SHA-256 for dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz
is 08d33ca6a6db98dbc8685a6205015bf35495095470985e4868cb9172e7712b79.
Compare against a trusted copy. A checksum alone cannot authenticate a publisher.

    grep '  dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz$' SHA256SUMS | sha256sum -c -
    tar -xzf dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz
    cd dpa-0.5.0-host
    ./install.sh --check

Check your installed executable with ./dpa doctor llama-server,
./dpa doctor transformers, ./dpa doctor vllm, ./dpa doctor sglang or ./dpa doctor torchrun before loading weights. You can use its absolute
path instead. These static checks cover files and dependency discovery.
Model and bank compatibility are checked separately during use.

In Bash 4.4+ use the name of a supported command on PATH and the actual
path of a directory holding banks for the exact model artifact.

    source ./activate llama-server --banks /path/to/banks
    llama-server -m /path/to/model.gguf --port 8080

For the installed Transformers 5.26.0 CLI in its own environment, use
a separate shell and HF banks bound to your local text-only checkpoint.

    source ./activate transformers --banks /path/to/hf-banks
    transformers serve /path/to/local-model

For the NVIDIA runner of vLLM 0.36.0, use a local text Qwen4Exp checkpoint
and its matching HF banks.

    source ./activate vllm --banks /path/to/hf-banks
    vllm serve /path/to/local-model

For SGLang 1.0.1, use the Python HTTP server and a local text-capable
Qwen4ExpForConditionalGeneration checkpoint.

    source ./activate sglang --banks /path/to/hf-banks
    sglang serve /path/to/local-model

Use your existing graph policy or keep your explicit eager options.
If VLLM_PLUGINS or SGLANG_PLUGINS is set for the selected
engine, its allowlist must include sekai_dpa. Initial connection requires
starting the server with the extension. Keep your other arguments and environment. The server handles HTTP, client
authorization, scheduling, model placement and sampling directly. DPA uses
the installed engine's PLE step. It opens no port, adds no engine flags
and sets no slot count. The Transformers adapter consumes only dpa_banks
before the server validates the remaining fields. The host may adjust its
own effective settings for the hardware and model, just as in a plain launch.
Use trusted clients and a trusted local bank directory.

## Select banks through the API

With ru.dpa and style.dpa in the catalog, POST to /v1/chat/completions.
Use the model identifier accepted by your own server in place of local.

    {"model":"local","messages":[{"role":"user","content":"Hello"}],"dpa_banks":["ru","style"]}

An empty list selects the base model. Omitting dpa_banks selects any pinned
--bank defaults or otherwise the base model. Invalid names and incompatible
files return HTTP 400. Add, remove or atomically replace .dpa files in
--banks without restarting. Existing requests retain their snapshots.
X-DPA-Domain identifies the verified selection. All four servers accept
the field on /v1/completions. Transformers serve, vllm serve and sglang
serve also support /v1/responses. On SGLang the same field is available
on POST /generate. The Transformers eager runner accepts concurrent requests through one or several API
workers and executes generation jobs sequentially. The limit for HF banks
is 16 files and 32 MiB per request. For llama-server the limits are 20 files
and 64 MiB.

In llama-server, vllm serve and sglang serve, requests can use different
banks concurrently, including in one physical batch. Reusing a prompt prefix
requires the same selection. A different domain triggers recomputation of
that prefix without changing the server's cache configuration.

vLLM and SGLang retain the client's cache_salt. The vLLM adapter reserves
_sekai_dpa_v1 in vllm_xargs. The SGLang adapter also preserves cache
separation by extra_key and reserves its dpa-ple-v1: prefix. A private temporary
directory holds a copy of each selected bank revision until the server
exits. Check available space if frequently replacing large banks.

Use dpa-off to restore the command in this shell for future launches.
For other shells or service launchers create a separate executable once.

    ./dpa link llama-server --banks /path/to/banks -o ~/llama-server-dpa
    ~/llama-server-dpa -m /path/to/model.gguf --port 8080

For Transformers serve, substitute the engine command and bank directory.

    ./dpa link transformers --banks /path/to/hf-banks -o ~/transformers-dpa
    ~/transformers-dpa serve /path/to/local-model

For vLLM the same launcher workflow is available.

    ./dpa link vllm --banks /path/to/hf-banks -o ~/vllm-dpa
    ~/vllm-dpa serve /path/to/local-model

A persistent SGLang launcher uses the same local command.

    ./dpa link sglang --banks /path/to/hf-banks -o ~/sglang-dpa
    ~/sglang-dpa serve /path/to/local-model

For an existing Transformers application using local tensor parallelism,
select its torchrun environment. Keep the application's launch flags.

    source ./activate torchrun --banks /path/to/hf-banks
    torchrun --standalone --nproc-per-node=2 my_app.py

Each process uses the same model call, such as
`model.generate(**inputs, dpa_banks=["style"])`. For a default selection,
connect with --bank FILE and use the existing calls unchanged. A fresh
forward accepts the same keyword. The host gathers the PLE columns.
DPA checks the selection across processes before inference and keeps the
same bank revision until generate completes. This is the application's
Python API. The server commands retain their separate compatibility limits.

For an arbitrary Python app, supply the interpreter and keep the existing
app arguments. Generic Python launchers and llama-cli use a fixed selection
per process.

    ./dpa link /path/to/venv/bin/python --bank /path/to/hf-bank.dpa -o ~/python-dpa
    ~/python-dpa my_app.py

The first verification reads all model files. A diagnostic line containing
DPA evaluated confirms the adapter ran. A positive hits count on a known
trigger confirms activation of bank rows. A successful HTTP response alone
cannot confirm this. The standalone routing check uses synthetic data.
For a trained example through an installed server, follow
[Try a first bank](RELEASE_NOTES.md#try-a-first-bank).

## Scope

For the trained-bank 35B experiment we used the public b13815 adapter on two RTX 2080 Ti cards. Earlier adapter checks used a source GGUF with an empty PLE placeholder. Verify that your GGUF contains its real PLE data. Shape checks cannot establish that a table is populated. With concurrent requests, identical selections can yield different token scores or text compared with serial execution.

| Host | Evidence | Conditions |
|---|---|---|
| llama-server | b13368 and b13815 CPU/CUDA integration checks. Full Qwen4Exp 35B-A3B with populated PLE on b13815 CUDA 13.5 | One local GGUF, Q8_0 PLE table and projections, concurrent text slots, no disk cache, MTP or LoRA |
| llama-cli | Launch and evaluation smoke test on b13815 CPU | Same version checks and model constraints |
| Transformers serve 5.26.0 | Stock CLI and HTTP with miniature Qwen4Exp and Qwen4Moe models, CPU and CUDA, JSON and streaming | Verified serving files, PyTorch autoload, one local unquantized text checkpoint, eager generation, no continuous batching or compilation |
| torchrun with Transformers 5.26.0 | Synthetic Qwen4Exp on two RTX 2080 Ti GPUs with NCCL and on two and four CPU ranks with Gloo, miniature Qwen4Moe on two CPU ranks | One local TP group, evenly split PLE columns, same unpadded sequence and synchronized calls across ranks, eager eval, fresh cache. Full 35B checkpoint unverified |
| Transformers 5.26.0 applications | Miniature Qwen4Exp and Qwen4Moe causal models, CPU and CUDA | Local unquantized safetensors, PyTorch autoload, one eager text sequence |
| vllm serve 0.36.0 | Stock server on RTX 3090, synthetic three-block Qwen4Exp, mixed batches, prefix caching, JSON and SSE | Local unquantized text safetensors, one NVIDIA rank, eager or piecewise prefill and full decode, no LoRA, speculative decoding, beam search or KV transfer. Full 35B checkpoint unverified |
| sglang serve 1.0.1 | Stock Python HTTP server on RTX 3090, synthetic three-block Qwen4Exp with dense attention and QSA using FlashAttention 2, concurrent mixed batches, prefix caching, JSON and SSE | Local unquantized safetensors, text only, eager or breakable prefill and full decode, one NVIDIA rank, one tokenizer worker, independent requests, no persistent session state, LoRA, speculation, mixed chunks or external cache. Full 35B checkpoint unverified |

The torchrun GPU test used FP16 and the built-in PyTorch reference path in
both runs. The offline test environment lacked the optional FLA kernel.
The adapter leaves the host kernel policy unchanged. The application must
coordinate rank calls and token selection. Use generate for cached decode
and start a fresh request after cancellation or a revision conflict.

The CUDA Graphs adapter reads the scheduler's live request order for each
step. PLE row lookup uses Triton from the engine environment. SGLang runs
the PLE part of breakable prefill eagerly and can replay the full decode.
The adapter uses additional device memory for active bank selections and
checks GPU status for each step. SGLang with overlapping scheduling
defers this check to the matching result before publication. Performance
depends on the workload. Distributed execution, torch.compile and MTP remain outside
the verified vLLM and SGLang profiles.

The SGLang QSA test on Ampere used a separate FlashAttention 2.8.3.post2
installation. On this system the native FA4 fallback failed during decode
even without DPA. A compiler warning about concurrent writes in the QSA
indexer remains unresolved. The test establishes API and PLE behavior on
synthetic examples, with no claim of numerical parity for every logit.

The native adapters use process-local dynamic loading, version-specific C++
symbols and llama.cpp evaluation callbacks. Projection corrections use CPU even with CUDA hosts.
Transformers uses a temporary PyTorch extension registration. vLLM uses a
process-local general plugin. SGLang uses its Python plugin registry. The host
needs access to its PLE computation. A remote text API alone is insufficient.

See README.md and START_RU.md inside the archive for requirements, unsupported
features, cache limits, optional installation, training and rollback. See
LICENSE and THIRD_PARTY.md for terms. No language-quality or throughput
improvement is claimed.
