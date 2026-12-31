# DPA Trainer · 0.5.0 Developer Alpha

Train a small PLE bank against a local Qwen4 checkpoint. The base model stays frozen.
This standalone tool needs no inference server or runtime archive. The full DPA
host kit already has `dpa train`. Use either distribution.

**Linux x86-64 · CPython 3.11–3.14 with venv · glibc 2.36+ · libcrypto.so.3 · GCC 12 level libstdc++**

## Start with three Russian examples

Download the trainer tarball and SHA256SUMS from the same release. From the
download directory, verify and unpack the trusted release.

```bash
grep '  dpa-trainer-0.5.0-alpha-linux-x86_64.tar.gz$' SHA256SUMS | sha256sum -c -
tar -xzf dpa-trainer-0.5.0-alpha-linux-x86_64.tar.gz
cd dpa-trainer-0.5.0
sha256sum --quiet -c SHA256SUMS
./dpa-trainer setup
./dpa-trainer demo "$HOME/dpa-ru-demo"
```

Setup downloads the CPU dependencies into an isolated per-user environment,
shared with the optional DPA HF trainer. For an offline installation use
`setup --wheelhouse DIR` with matching wheels. Leave the runtime environment
of your server separate. `DPA_PYTHON` selects an existing compatible interpreter.

The demo creates its **own miniature random Qwen4Exp** with a controlled
256-token vocabulary. It trains the three pairs in `trainer/ru.jsonl` for
24 steps, checks the first token with and without the bank and saves
`model/`, `banks/ru-smoke.dpa` and `results.json` in a new directory.
No production checkpoint or private training data is downloaded. If you
already have the separate example bank, use a fresh output path and pass
`--bank /path/to/ru-smoke.dpa` to demo to skip training. If the generated
checkpoint differs on your environment, train locally instead.

| Prompt | Expected first token with the example bank |
|---|---|
| Дождь стучит по | крыше |
| Снег лежит на | ветках |
| Кот уснул у | окна |

These are training examples. They test activation and restoration only.
The example bank cannot be used with a real 35B model.

## Train for your own checkpoint

Supply a trusted unquantized local HF Qwen4Exp or Qwen4Moe text checkpoint
compatible with the DPA PLE layout. Create a UTF-8 JSONL file. Each record
has a prompt and a positive completion, tokenized separately.

```json
{"prompt":"The library opens at","answer":" nine."}
```

```bash
mkdir -p "$HOME/banks"
./dpa-trainer inspect "$MODEL"
./dpa-trainer train "$MODEL" --data pairs.jsonl --output "$HOME/banks/style.dpa"
./dpa-trainer run "$MODEL" --bank "$HOME/banks/style.dpa" --prompt "The library opens at" --max-new-tokens 3
```

Use a new output filename. Only use data and checkpoints you may process.
Maximum 256 pairs, 4 MiB JSONL, 512 tokens per pair subject to context,
4096 distinct contexts and 1024 steps. The default checkpoint budget is
4 GiB. Full-size 35B training is unverified. Banks are checkpoint-specific.
A GGUF conversion changes identity. Never edit a bank header to force a match.

## Build and license

From a source checkout or an unpacked trainer directory, use
`bash trainer/build.sh ../trainer-build` with CMake 3.20+, GCC 12, Python,
OpenSSL development files and GNU coreutils. Use a new output directory.
The original sources are under `trainer/` and `src/`. DPA uses MPL-2.0.
See `LICENSE` and `THIRD_PARTY.md` in the archive.
