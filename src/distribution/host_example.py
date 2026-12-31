# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Offline, disposable Qwen4 example and optional client for a local Transformers server."""

import argparse
import http.client
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import tempfile
from types import SimpleNamespace

PROMPT = "word6 word7 word8"
NAME = "sample"
ROOT = Path(__file__).resolve().parents[2]


def request(enabled):
    return dict(prompt=PROMPT, temperature=0, max_tokens=3, dpa_banks=[NAME] if enabled else [])


def create(target):
    target = target.expanduser().absolute()
    parent = target.parent.resolve(strict=True)
    if parent == ROOT or ROOT in parent.parents:
        raise ValueError("choose a new directory outside the kit, e.g. ~/dpa-example")
    if os.path.lexists(target):
        raise ValueError("example destination already exists. Choose a new directory.")
    missing = [
        n
        for n in ("torch", "transformers", "tokenizers", "safetensors", "numpy")
        if importlib.util.find_spec(n) is None
    ]
    if missing:
        raise ValueError("missing " + ", ".join(missing) + ". Run dpa setup-hf or select DPA_PYTHON.")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
        USE_HUB_KERNELS="NO",
    )
    from dpa import Plugin
    from dpa_hf_cli import Checkpoint, train
    from test_adapter import Qwen4ExpForCausalLM, Qwen4ExpTextConfig, model_fixture
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    import torch

    torch.set_num_threads(1)
    api = Plugin(os.environ["DPA_LIB"])
    with tempfile.TemporaryDirectory(prefix=".dpa-example-", dir=parent) as temp:
        work = Path(temp) / "example"
        work.mkdir(mode=0o700)
        model = work / "model"
        banks = work / "banks"
        banks.mkdir()
        model_fixture(Qwen4ExpForCausalLM, Qwen4ExpTextConfig).save_pretrained(model)
        raw = Tokenizer(models.WordLevel({f"word{i}": i for i in range(256)}, unk_token="word0"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=raw,
            bos_token="word253",
            pad_token="word254",
            eos_token="word255",
            unk_token="word0",
            model_max_length=128,
            model_input_names=["input_ids", "attention_mask"],
        )
        tok.chat_template = "{% for message in messages %}{{message['content']}}{% endfor %}"
        tok.save_pretrained(model)
        data = work / "examples.jsonl"
        data.write_text(json.dumps(dict(prompt=PROMPT, answer="word51")) + "\n")
        cp = Checkpoint(model, 1)
        info = train(
            cp,
            SimpleNamespace(data=data, output=banks / (NAME + ".dpa"), device="cpu", epochs=4, lr=0.05),
            api,
        )
        if info["steps"] != 4 or info["addresses"] != 16:
            raise ValueError("unexpected example training result")
        manifest = dict(cp.identity, entries={NAME: info["sha256"]})
        with api.prepare(banks, manifest, []) as base, api.prepare(banks, manifest, [NAME]) as active:
            reference = dict(base=base.domain, sample=active.domain, sha256=info["sha256"])
        for name, value in (("reference", reference), ("base", request(False)), (NAME, request(True))):
            (work / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n")
        # Reserve the destination exclusively. Never merge into another directory.
        target.mkdir(mode=0o700)
        work.replace(target)
    print(f"Created a tiny random Qwen4Exp, one positive example and banks/sample.dpa in {target}")
    print(f"4 CPU training steps, 16 addresses. Bank SHA-256 {info['sha256']}")
    print("Use the installed Transformers 5.26.0 serving environment in Bash.")
    print(
        "source",
        shlex.quote(str(ROOT / "activate")),
        "transformers --banks",
        shlex.quote(str(target / "banks")),
        "--trace",
    )
    print(
        "transformers serve",
        shlex.quote(str(target / "model")),
        "--host 127.0.0.1 --port 8765 --device cpu --attn-implementation eager --dtype float32",
    )
    print("Once ready, in another terminal run")
    print(shlex.quote(str(ROOT / "dpa")), "demo --check-api", shlex.quote(str(target)))


def query(port, enabled):
    # No proxy, redirects, credentials or path supplied by the example.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        conn.request(
            "POST", "/v1/completions", json.dumps(request(enabled)), {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(
                f"example request returned HTTP {response.status}. Check the host and catalog."
            )
        domain = response.getheader("X-DPA-Domain")
        try:
            result = json.loads(response.read(1 << 20))["choices"][0]["text"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ValueError("unexpected completion response") from error
        if not isinstance(result, str) or not result.strip():
            raise ValueError("expected a nonempty completion")
        return domain, result
    except (OSError, http.client.HTTPException) as error:
        raise ValueError(
            f"cannot reach the example on 127.0.0.1:{port}. Check server readiness. {error}"
        ) from error
    finally:
        conn.close()


def check_api(target, port):
    if not 1 <= port <= 65535:
        raise ValueError("expected a TCP port in 1..65535")
    with (target.expanduser() / "reference.json").open("rb") as f:
        ref = json.loads(f.read(4097))
    if (
        not isinstance(ref, dict)
        or not all(
            isinstance(ref.get(k), str) and re.fullmatch("[0-9a-f]{64}", ref[k]) for k in ("base", NAME)
        )
        or ref["base"] == ref[NAME]
    ):
        raise ValueError("invalid example reference")
    answers = []
    for name in ("base", NAME, "base"):
        domain, text = query(port, name == NAME)
        if domain != ref[name]:
            raise ValueError(
                f"missing or unexpected X-DPA-Domain for {name}. Check activation, model and bank."
            )
        answers.append(text)
        print(name, domain[:16], json.dumps(text))
    if answers[0] != answers[2] or answers[0] == answers[1]:
        raise ValueError("expected a changed sample answer and an exact return to base")
    print("PASS  Verified base -> sample -> base through the installed server.")


def main(args):
    parser = argparse.ArgumentParser(prog="dpa demo", description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--example", type=Path, help="create a new example directory using the optional CPU trainer"
    )
    group.add_argument(
        "--check-api", type=Path, help="test the running example on 127.0.0.1 using its directory"
    )
    group.add_argument("--trainer", action="store_true", help="temporary trainer self-test")
    parser.add_argument("--port", type=int, help="example server port for --check-api (default 8765)")
    opts = parser.parse_args(args)
    if opts.port is not None and opts.check_api is None:
        parser.error("--port requires --check-api")
    if opts.example is not None:
        create(opts.example)
    elif opts.check_api is not None:
        check_api(opts.check_api, 8765 if opts.port is None else opts.port)
    elif opts.trainer:
        from quickstart import main as start

        return start(["demo", "--trainer"])
    else:
        from quickstart import demo

        return demo()
    return 0
