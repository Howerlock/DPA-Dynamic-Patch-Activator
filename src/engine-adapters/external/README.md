# DPA 0.5.0 Developer Alpha · External engines

SEKAI | EVA Engineering · [По-русски](START_RU.md)

Your installed engine opens the model and owns sampling and generation.
This archive contains two llama.cpp adapters, a Python extension, the DPA bank
runtime and an optional Transformers trainer. It contains no inference engine,
weights or trained banks. Use trusted local files only.

## First connection

Verify the archive, extract it on Linux x86-64 and open Bash in
dpa-0.5.0-host. Run `./install.sh --check`. Installation is optional.

Already have a compatible bank? Run `./dpa doctor` with the name of your
host. Enable a catalog with `source ./activate`, start your usual server
command and add `"dpa_banks":["style"]` to a request for style.dpa. Use
`[]` for base. The initial connection takes effect at process startup.
Subsequent selections require no restart. Your host owns the slots, device
placement and configuration files.

For a first bank try the [CPU example](#cpu-example). To check routing
without weights or a network, use `./dpa demo`.

## Check an installed engine

Check SHA256SUMS against a trusted source, extract on Linux and enter the kit.
Choose the command corresponding to your server. Absolute paths also work.

    ./dpa doctor llama-server
    ./dpa doctor transformers
    ./dpa doctor vllm
    ./dpa doctor sglang
    ./dpa doctor torchrun

The llama.cpp check verifies the executable and matching library hashes.
The Transformers check uses the CLI's own interpreter to check serving files
and discover required packages. The vLLM and SGLang checks verify selected
installed sources and plugin eligibility. None of these checks
install software, start a server or evaluate a model. A static check
cannot verify imports, hardware, checkpoint or bank compatibility.

## Connect an existing llama-server

In Bash 4.4+ select a local bank directory for the current shell and keep the same command.

    source ./activate llama-server --banks /path/to/banks
    llama-server -m /path/to/model.gguf --port 8080

Use dpa-off to restore the original command for subsequent launches.
Activation defines a temporary function in the current shell. It does not
edit PATH or shell startup files, export hooks or affect running processes.
An explicit engine path is accepted at activation. Use the short command
name to start it. The same pattern works with llama-cli, python or python3.
Use one activation at a time in ordinary Bash without allexport or POSIX mode.

## Per-request selection on llama-server

Put compatible ru.dpa and style.dpa files in the --banks directory. POST a
normal JSON request to /v1/chat/completions with the extra field dpa_banks.

    {"model":"local","messages":[{"role":"user","content":"Hello"}],"dpa_banks":["ru","style"]}

An explicit list replaces the defaults. An empty list requests the base
model. Omitting the field selects the pinned --bank files, or the base model
if none were provided. A pinned name takes precedence over a catalog file.
The API accepts up to 20 unique local names and 64 MiB of bank data.
Use ASCII letters, digits, dots, underscores or hyphens, starting with a
letter or digit. Double dots, paths and symlinks are rejected. Unknown,
duplicate and incompatible selections return HTTP 400 before inference.

Add, remove or replace files in --banks while the server runs. Write to a
temporary file in the same directory and rename atomically. Each admitted
request holds its own copy, including throughout streamed generation.
X-DPA-Domain identifies the verified selection. The installed server handles
authentication, HTTP, streaming, cancellations and scheduling directly.
DPA reads dpa_banks on generation requests and forwards the original body.
It opens no listener. Keep the same server arguments, LLAMA_ARG_* options,
GPU placement, cache policy, sampling settings and request parameters.
The host can still adjust its effective settings for the model, for example
disabling KV shifts in an incompatible context. Check its startup messages.

Simultaneous requests can select different banks, even in the same physical
batch. The engine chooses the number of slots. A cached prefix is valid only
with its original bank domain. On a mismatch only that incompatible prefix
must be recomputed. The host still decides when and how to cache. Use
--trace for slot and domain counts. The adapter adds a per-request memory
cost for the selected banks. Limit access to trusted clients.

## Per-request selection on vLLM

Use an operational vLLM 0.36.0 installation with the native NVIDIA runner.
Enable DPA in the same Bash environment and keep your existing arguments.

    source ./activate vllm --banks /path/to/hf-banks
    vllm serve /path/to/local-model

For a service use a separate executable and keep the rest of the host arguments.

    ./dpa link vllm --banks /path/to/hf-banks -o ~/vllm-dpa
    ~/vllm-dpa serve /path/to/local-model

The installed CLI discovers a temporary vllm.general_plugins entry point.
If VLLM_PLUGINS is set, the operator must already allow sekai_dpa. DPA never
adds flags, changes the allowlist or sets concurrency.
Keep --enforce-eager if you already use it. Initial activation requires a new
process. Bank changes take effect on new requests in the running process.

Use dpa_banks on /v1/completions, /v1/chat/completions or /v1/responses.
Use [] for the base, omit for pinned defaults, or supply up to 16 names
and 32 MiB combined. For example, with the model name accepted by the server

    {"model":"local","prompt":"Hello","dpa_banks":["style"]}

X-DPA-Domain reports the verified selection. The worker follows the actual
packed request order, including batches mixing several selections. Prefix
hashes for active banks include a domain key alongside any user cache_salt.
DPA leaves the native cache setting unchanged. The _sekai_dpa_v1 key in
vllm_xargs is reserved. One private copy of each selected bank revision
remains on disk for preempted or queued jobs until server exit. Budget
temporary space accordingly. Trust the server operator and local clients.

This alpha targets an unquantized local Qwen4ExpForCausalLM safetensors
checkpoint, text only, NVIDIA, one rank, one PLE layer at ID 2, vocabulary
248320, hidden width 2048 and 16 heads of width 128. No speculation, LoRA,
remote model code, external KV transfer, beam search or torch.compile.
The eager PLE bridge reads token metadata on the CPU for batches with banks.
For CUDA Graphs see below. Matching package files cannot guarantee that
your GPU can execute a given attention configuration.

The stock server was exercised with a synthetic three-block checkpoint on
an RTX 3090. For the optional offline test, use Transformers 5.26.0 to
create a new fixture directory, then run the harness on an idle GPU. The
fixture needs about 2.5 GB of disk. The harness starts two successive test
servers on loopback with explicit test-only settings and temporary banks.

    python -I -B src/qualification/make_vllm_fixture.py /new/fixture
    CUDA_VISIBLE_DEVICES=0 python -I -B src/qualification/test_vllm_serve.py . "$(command -v vllm)" /new/fixture

## Per-request selection on SGLang

Use an existing SGLang 1.0.1 Python HTTP server and the local
Qwen4ExpForConditionalGeneration checkpoint supported by that server.
Enable DPA once before starting the process. In Bash

    source ./activate sglang --banks /path/to/hf-banks
    sglang serve /path/to/local-model

For a service, create a separate launcher instead

    ./dpa link sglang --banks /path/to/hf-banks -o ~/sglang-dpa
    ~/sglang-dpa serve /path/to/local-model

Keep your own host, port, model, memory, capture and scheduling options.
If you already disable graphs for both phases, keep those flags.
The adapter refuses incompatible commands without adding flags, enabling
plugins in a restricted allowlist or rewriting settings.
If you use SGLANG_PLUGINS, it must already allow sekai_dpa.

Use dpa_banks on /generate or the same three OpenAI routes as vLLM.
For example, POST /generate with a compatible file named style.dpa

    {"text":"Hello","dpa_banks":["style"],"sampling_params":{"max_new_tokens":64}}

Send [] to use the base. Omit the field to use pinned defaults. The limit
is 16 names and 32 MiB combined per request. Keep temporary disk space
for one private copy of each distinct revision until the server exits.
X-DPA-Domain identifies the selection. The scheduler associates a revision
with each request and checks row order before PLE projection. The native
prefix cache can stay enabled. The user cache_salt and extra_key still
separate tenants. The extra_key prefix dpa-ple-v1: is reserved.

Text only, local unquantized safetensors, the same PLE dimensions as above,
one NVIDIA rank and one tokenizer worker. Concurrent requests can use
different banks. Use stateless requests. Persistent session state, media,
LoRA, speculative decoding, mixed chunk mode, external caches, distributed
workers and custom server applications are outside this profile.
Use a trusted server and trusted clients. Test the unmodified engine first.
The adapter does not supply attention kernels.

For a synthetic test, generate the model in the Transformers 5.26.0
environment and run the second command in the SGLang environment.
Use a new directory and an idle test GPU. The harness supplies its own
test settings and checks both the original and the attached server.

    python -I -B src/qualification/make_vllm_fixture.py /new/fixture --sglang
    CUDA_VISIBLE_DEVICES=0 python -I -B src/qualification/test_vllm_serve.py . "$(command -v sglang)" /new/fixture

The stock SGLang BF16 runner can vary in reported log probabilities
between identical requests. The test checks stable tokens and domains,
bounds the spread of the winning token's log probability to 1/32 on
serial trials and requires an exact top-five match across paired samples.
It reports mixed-batch drift separately. Synthetic fixtures only accept
the test prompts. Do not use them to serve arbitrary text.

### CUDA Graphs on vLLM and SGLang

Use the server's own graph policy. The tested NVIDIA profiles are vLLM
piecewise prefill with full decode and SGLang breakable prefill with full
decode. SGLang itself executes the PLE block eagerly inside breakable prefill.
Both also support explicit eager execution. Other capture strategies,
torch.compile, distributed execution and speculative decoding are unverified.
The engine environment supplies PyTorch and Triton. The first run may need
time and space to compile kernels and capture graphs.

Graphs keep a fixed dispatch table. On each step DPA binds the active rows
in scheduler order, checks their boundaries or request slots on the GPU and
updates only exact PLE matches before projection. The worker retains one
device index per distinct live bank selection. Allow 76 bytes per context
and 512 bytes per stored head row plus temporary PLE rows and runtime
overhead. Each step checks a small GPU status record. With overlapping
SGLang execution the check follows the corresponding result and runs before
publication. Other paths check at the end of the current step. Measure
performance for your workload. With --trace, replay=1 means the GPU step
ran without invoking the projection hook again in Python.

In the test commands above append --graphs to test_vllm_serve.py's arguments
to exercise the engine's defaults. The additional decode-only comparison
stops at the trigger. It checks domains, the reference winner and probability
drift. A different winner requires the same top five IDs, a tie on one side,
both scores within 1/32 and a winner absent from the other controls' top five.
The ordinary 18-client test still requires three matching generated tokens.
Without --graphs the tests use explicit eager
settings. To compare both capture layouts with native DPA rows, run

    CUDA_VISIBLE_DEVICES=0 python -I -B src/qualification/test_graph_rows.py .

The optional --sglang-qsa variant requires a working native QSA backend.
For an offline check of the SGLang and vLLM queue contracts without engines
or model files, run python3 -I -B src/qualification/test_serve_queue.py .

## Per-request selection on Transformers serve

Use an environment with a working Transformers 5.26.0 server and PyTorch
backend autoload. From the kit in Bash, keep your existing server command.

    source ./activate transformers --banks /path/to/hf-banks
    transformers serve /path/to/local-model

For a persistent launcher use the following equivalent commands.

    ./dpa link transformers --banks /path/to/hf-banks -o ~/transformers-dpa
    ~/transformers-dpa serve /path/to/local-model

The same dpa_banks field works on /v1/chat/completions, /v1/completions and
/v1/responses. For example, POST this body to /v1/completions.

    {"prompt":"Hello","dpa_banks":["style"]}

Default selection, an explicit list, [] for base, atomic replacement, HTTP 400
and X-DPA-Domain work as above. Use up to 16 names and 32 MiB per request
here. Only dpa_banks is consumed before native field validation. The server
owns its endpoints, streaming, model process and queue. Multiple API workers
can send independent selections. The host's eager GenerateRunner processes
one generation at a time. This is not a mixed-batch backend.

Use one local unquantized text-only Qwen4Exp or Qwen4Moe safetensors model
with the matching HF banks. A single unpadded sequence and fresh DynamicCache
are supported. The adapter checks the installed serving files and rejects
compilation, continuous batching, remote code and quantization. No flags
are changed for you. Native server dependencies are supplied by the host.
The kit includes an end-to-end test in src/qualification/test_hf_serve.py.

## Persistent launcher for another shell or service

Use an absolute engine path if the program is outside PATH. The following
one-time step creates a launcher in your home directory.

    ./dpa link llama-server --banks /path/to/banks -o ~/llama-server-dpa

Start the launcher with your normal model and server arguments.

    ~/llama-server-dpa -m /path/to/model.gguf --port 8080

Connect your usual client to that server. The original llama-server still
starts without DPA. To try one command without creating a launcher, run

    ./dpa attach --bank /path/to/style.dpa -- llama-cli -m /path/to/model.gguf

Use --trace before the separator for per-batch diagnostics. Look for
`DPA evaluated` and a nonzero `hits` on a known trigger. A miss is valid.
The host may evaluate setup tokens before the first user request.
A startup message alone does not verify a hit. Repeating --bank combines
pinned defaults. The llama-cli and generic Python launchers use a fixed set
per process. Transformers serve, vllm serve and sglang serve take a selection on each request. Never import caches from another selection.

The launcher records absolute paths and bank checksums. Keep the kit and files
in place. It never overwrites another file. Remove just your launcher to undo
the link. For an optional managed installation, run ./install.sh and then use
~/.local/bin/dpa link. Remove that installation with ./install.sh --uninstall
from the matching extracted archive. Recreate links after moving files.
./dpa demo checks synthetic routing with no model. ./install.sh --check checks
the kit. Neither command starts your server.

## Tested llama.cpp scope

* Linux x86-64, glibc 2.36+, Bash, Python 3.11+, libcrypto.so.3 and GCC 12
  level libstdc++. The engine's own requirements still apply.
* Official Ubuntu x64 llama-server and llama-cli binaries at
  [b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)
  and [b13815](https://github.com/ggml-org/llama.cpp/releases/tag/b13815),
  CPU and CUDA 13.5 packages. Keep their matching shared libraries together.
  Use ./dpa doctor to see recognized builds. Unknown builds are rejected.
* A single local Qwen4Exp GGUF with unscaled Q8_0 PLE table and Q8_0 projections.
  A bank must match the exact artifact. Check with
  `./dpa verify /path/to/model.gguf --bank test=/path/to/bank.dpa`.
  Initial verification reads the entire model. Keep it immutable while open.
* Text only. Keep your normal command, including automatic fit, warmup,
  repacking, batch sizes, context shifts and parallelism. Use a local model
  path in -m, --model or LLAMA_ARG_MODEL. Allow about 80 MiB of host memory
  for two FP32 projection matrices on the first hit. Corrections run on CPU,
  including for GPU hosts. This can reduce throughput.
* External slot files, persistent disk prompt caches, MTP, draft models,
  multimodal requests, LoRA and alternate metadata are outside this alpha.
  Unsupported configurations can fail at startup or at evaluation. DPA does
  not silently change host options to make an incompatible configuration run.
* The Linux dynamic loader selects this extension only for the named process.
  It uses the evaluation API and version-specific C++ symbols for request
  routing, prefix compatibility and native PLE history. Never swap shared
  libraries between builds. No engine file or system configuration is edited.

## Tensor-parallel Transformers applications

Use the existing torchrun environment of a working Qwen4 application. The
example uses two local workers. Keep the rank count, devices, precision and
sampling settings of your own supported launch.

    ./dpa doctor torchrun
    source ./activate torchrun --banks /path/to/hf-banks
    torchrun --standalone --nproc-per-node=2 my_app.py

A separate launcher also works with ./dpa link torchrun --banks DIR -o FILE.
For a fixed default, use --bank FILE.dpa and keep application calls unchanged.
To select banks per request, pass the optional keyword in the native API
on every rank. Only the model instance in the selected process is wrapped.
No dependency files or host arguments are modified.

    answer = model.generate(**inputs, dpa_banks=["style"])
    scores = model(**inputs, use_cache=False, dpa_banks=[]).logits

An explicit [] selects base. Omission uses the pinned defaults or base.
Pinned names take priority. Use up to 16 banks and 32 MiB. Atomically replace a
catalog file for the next call. The active generate call holds one immutable
selection across prefill and decode. A different revision or invalid file on
one rank rejects admission across the group. Start a fresh request after a
rejection. The application must coordinate sampling, callbacks and collective
ordering. Token agreement adds a small collective at each model step.
The host is responsible for recovery from a lost process or transport failure.

Use Transformers 5.26.0 and Accelerate with PyTorch backend autoload enabled.
The application initializes the process group and opens a local text-only
unquantized safetensors Qwen4ExpForCausalLM or Qwen4MoeForCausalLM with its
native TP plan. DPA requires a single local world with evenly split
embedding_colwise PLE weights. The host gathers each 128-wide head before DPA
corrects it. Each process reads the checkpoint for verification on first use.
Keep the checkpoint immutable. The adapter checks the installed HF files,
loaded geometry and identity. It assumes a trusted unmodified host model.

Use synchronous eager eval with the same request on all ranks. One unpadded
text sequence per call, a fresh forward or generate with its own DynamicCache.
No external cache reuse, beam expansion, compilation or pipeline parallelism.
This Python entry point is separate from Transformers serve, vLLM and SGLang.

## Python applications

Use the interpreter and dependencies of the existing app. Its normal
from_pretrained call must identify a local, unquantized safetensors checkpoint
with config.json and tokenizer.json. The app loads its own weights once.

    ./dpa link /path/to/venv/bin/python --bank /path/to/style.dpa -o ~/python-dpa
    ~/python-dpa my_app.py

You may also supply a Python console script directly to link or attach.
Its name is arbitrary. Its first line must point directly at Python without
flags, or use /usr/bin/env python3. The same model restrictions apply.

The launcher exposes a temporary PyTorch extension entry point to this process
tree. No pip installation in the app environment is required. Keep Python
environment processing and PyTorch backend autoload enabled. Use one eager,
single-device, single-threaded Qwen4ExpForCausalLM or Qwen4MoeForCausalLM
in eval mode. Only one unpadded text sequence and fresh DynamicCache are
supported. No compilation, graph capture or speculative decoding.
Miniature Transformers 5.26.0 models were tested on CPU and CUDA. The adapter
reads checkpoint files for hashing without loading another model. Use
--max-weight-gib to cap that read below the default 1024 GiB ceiling.
The standalone trainer keeps its own allocation limit.
A Python app that never calls a supported
layer can produce plain outputs. Treat it as unverified until the evaluation
message appears. A normal exit without verification produces status 78.

The generic Python SGLang layer experiment is separate from the versioned
sglang serve plugin. Neither the SGLang nor the vLLM server test uses
a full 35B checkpoint. A standard
HTTP endpoint cannot expose PLE. Closed, statically linked or remote-only
engines require a compatible extension point from their maintainers.

## CPU example

Use an environment with a working Transformers 5.26.0 serving CLI and
its serving dependencies. The example creates a tiny random Qwen4Exp
locally. Its tokens are placeholders. There is no model download.
The optional setup-hf command installs the isolated CPU trainer, which
is separate from the HTTP server. Skip setup if the trainer is ready.

In the kit directory in your serving environment, run

    ./dpa doctor transformers
    ./dpa setup-hf
    ./dpa demo --example "$HOME/dpa-example"
    source ./activate transformers --banks "$HOME/dpa-example/banks" --trace
    transformers serve "$HOME/dpa-example/model" --host 127.0.0.1 --port 8765 --device cpu --attn-implementation eager --dtype float32

Choose a new directory outside the kit. The example creates the model,
one positive pair in examples.jsonl, a bank trained for four steps in
banks/sample.dpa, the expected domains and two example request bodies
in base.json and sample.json. The CPU flags above are explicit settings
for this demo server. Keep your own settings for other deployments.

Once ready, from the kit directory in a second terminal run

    ./dpa demo --check-api "$HOME/dpa-example"

The client sends three requests to /v1/completions on 127.0.0.1. It checks
X-DPA-Domain, a changed completion with the bank, and exact restoration.
On the test build the first token went from word69 to word51 and back.
If the port is busy, select another with --port on both commands.
Stop the example server with Ctrl+C and run `dpa-off` in the first terminal.
The example files remain in your chosen directory. Use this bank only
with the generated model.

## Optional HF trainer

    ./dpa setup-hf
    ./dpa demo --trainer
    ./dpa train /path/to/hf --data examples.jsonl --output /path/to/banks/style.dpa
    ./dpa verify /path/to/hf --bank style=/path/to/banks/style.dpa

Each UTF-8 JSONL record holds one prompt and its desired continuation.
The two strings are tokenized separately. Include any leading space required
in the answer.

    {"prompt":"The sky at dusk was","answer":" pale blue."}

Choose a new output filename. The trainer refuses overwrites. With the same
catalog open, request `"dpa_banks":["style"]` after training. The trainer
accepts up to 256 pairs in 4 MiB, 512 tokens per pair within the model's
context, 4096 distinct prediction contexts and 1024 steps in total. The
default weight read budget is 4 GiB. Use --max-weight-gib with train and
verify for larger checkpoints only with sufficient memory. Training on a
full 35B model remains unverified.

The CPU trainer requires CPython 3.11–3.14 with venv. Setup downloads dependencies
unless given --wheelhouse DIR. No model is downloaded. A bank trained on
an HF checkpoint is bound to that checkpoint. It does not transfer automatically
to GGUF. Do not edit bank headers to force a match.

## License

Copyright (c) 2026 SEKAI | EVA Engineering contributors

The original DPA code and documentation in this kit are licensed under the
[Mozilla Public License 2.0](LICENSE) (MPL-2.0). The corresponding sources,
including the trainer and adapters, are included in `src/`. You can use DPA
commercially. When distributing binaries, make the corresponding covered
source, including your changes, available under MPL-2.0 and tell recipients
how to obtain it. Keep the applicable notices. Separate files that contain
no covered code can use other terms.

Run `./dpa license` to read the license and [component notices](THIRD_PARTY.md).
Check terms for models, training data and separate banks independently.

## Maintainers

The src directory contains the DPA sources. Only maintainers rebuilding DPA
need upstream headers. Place the two upstream source trees in b13368-src
and b13815-src under HEADER_ROOT, using the commits in THIRD_PARTY.md.
Verify src/engine-adapters/external/HEADERS.sha256 from HEADER_ROOT and run
bash src/distribution/build_host.sh NEW_DIR HEADER_ROOT. Only the DPA sources
are compiled. See LICENSE and THIRD_PARTY.md for terms.
