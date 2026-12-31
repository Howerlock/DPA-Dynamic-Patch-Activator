# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Build a tiny local Qwen4Exp fixture, train a bank and check first-token routing."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace


def create(target, data, api, supplied=None):
    target = Path(target).expanduser().absolute()
    if os.path.lexists(target):
        raise ValueError("choose a new output directory")
    import torch
    from dpa_hf_cli import Checkpoint, train
    from test_adapter import model_fixture, Qwen4ExpForCausalLM, Qwen4ExpTextConfig
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    torch.set_num_threads(1)
    words = {
        6: "Дождь",
        7: "стучит",
        8: "по",
        51: "крыше",
        9: "Снег",
        10: "лежит",
        11: "на",
        144: "ветках",
        12: "Кот",
        13: "уснул",
        14: "у",
        78: "окна",
    }
    pairs = [json.loads(row) for row in data.read_text(encoding="utf-8").splitlines()]
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp) / "demo"
        work.mkdir()
        model, catalog = work / "model", work / "banks"
        catalog.mkdir()
        model_fixture(Qwen4ExpForCausalLM, Qwen4ExpTextConfig).save_pretrained(model)
        raw = Tokenizer(
            models.WordLevel(
                {words.get(i, f"word{i}"): i for i in range(256)}, unk_token="word0"
            )
        )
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
        tok.chat_template = (
            "{% for message in messages %}{{message['content']}}{% endfor %}"
        )
        tok.save_pretrained(model)
        cp = Checkpoint(model, 1)
        for pair in pairs:
            if 0 in cp.encode(pair["prompt"]) + cp.encode(pair["answer"]):
                raise ValueError("unexpected token in the demo data")
        bank = catalog / "ru-smoke.dpa"
        if supplied is None:
            info = train(
                cp,
                SimpleNamespace(data=data, output=bank, epochs=8, lr=0.1, device="cpu"),
                api,
            )
        else:
            from dpa_hf_cli import bounded, sha

            raw_bank = bounded(Path(supplied), 1 << 20)
            info = {"sha256": sha(raw_bank), "prebuilt": True}
            bank.write_bytes(raw_bank)
        info["output"] = "banks/ru-smoke.dpa"
        summary = check(cp, bank, api, pairs)
        result = dict(identity=cp.identity, training=info, tests=summary)
        (work / "results.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        target.mkdir(mode=0o700)
        work.replace(target)
        print(json.dumps(result, ensure_ascii=False, indent=2))


def check(cp, bank, api, pairs):
    import torch
    from dpa_hf_cli import prepare, sha
    from dpa_transformers import attach

    model = cp.load("cpu")
    summary = []
    with (
        torch.inference_mode(),
        prepare(api, cp, bank.parent, bank.stem, sha(bank.read_bytes())) as snap,
    ):
        for pair in pairs:
            ids = torch.tensor([cp.encode(pair["prompt"])])

            def first():
                out = model(input_ids=ids, use_cache=False)
                return int(out.logits[0, -1].argmax())

            before = first()
            with attach(model, snap) as session:
                active = first()
                hits = session.hits
            after = first()
            expected = cp.encode(pair["answer"])
            if (
                before != after
                or hits != 16
                or active == before
                or [active] != expected
            ):
                raise ValueError(
                    "RU smoke check failed. Check model identity and CPU dependencies."
                )
            summary.append(
                dict(
                    prompt=pair["prompt"],
                    base=before,
                    active=active,
                    restored=after,
                    completion=cp.tokenizer.decode([active]),
                    hits=hits,
                )
            )
    return summary
