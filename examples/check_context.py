# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Compare parameters inside an active PLE forward on the tiny RU Smoke fixture only."""

import argparse
import json
from pathlib import Path
import sys


def require(test, message):
    if not test:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path, help="directory created by dpa-trainer demo")
    parser.add_argument("--kit", type=Path, required=True, help="unpacked DPA Trainer or host")
    args = parser.parse_args()
    kit = args.kit.resolve()
    sys.path[:0] = [str(kit / "src" / path) for path in (
        "plugin", "distribution", "engine-adapters/transformers", "training/adapters")]
    import torch
    from dpa import Plugin
    from dpa_hf_cli import Checkpoint, prepare, sha
    from dpa_transformers import _embedding, attach

    torch.set_num_threads(1)
    api = Plugin(str(kit / "lib/libdpa_plugin.so.0.1.0"))
    cp = Checkpoint(args.demo / "model", 1)
    require(cp.identity["vocab"] == 256, "use the RU Smoke demo only")
    bank = args.demo / "banks/ru-smoke.dpa"
    model = cp.load("cpu")
    layer = _embedding(model)
    parameters = dict(model.named_parameters())
    require(any(p is layer.ngram_embedding.weight for p in parameters.values()), "missing PLE table")

    def raw(x):
        return x.detach().contiguous().reshape(-1).view(torch.uint8)

    frozen = {name: raw(p).clone() for name, p in parameters.items()}

    def check_parameters():
        current = dict(model.named_parameters())
        require(frozen.keys() == current.keys(), "parameter set changed")
        for name, p in current.items():
            require(p is parameters[name] and torch.equal(frozen[name], raw(p)), name)

    def compare(text, expected, snap):
        ids = torch.tensor([cp.encode(text)])
        observed = {}

        def forward():
            result = model(input_ids=ids, use_cache=False)
            check_parameters()
            return result.logits.detach().clone()

        def before_hook(module, inputs, output):
            observed["base"] = output.detach().clone()
            observed["reference"] = output

        def after_hook(module, inputs, output):
            check_parameters()
            require(torch.equal(raw(observed["reference"]), raw(observed["base"])),
                    "original embedding output was overwritten")
            observed["combined"] = output.detach().clone()

        off = forward()
        original = layer.register_forward_hook(before_hook)
        try:
            with attach(model, snap) as session:
                observer = layer.register_forward_hook(after_hook)
                try:
                    on = forward()
                finally:
                    observer.remove()
                require(session.hits == expected, "unexpected head count")
        finally:
            original.remove()
        back = forward()
        require(torch.equal(raw(off), raw(back)), "baseline did not return")
        base, combined = observed["base"], observed["combined"]
        require(torch.equal(raw(base[:, :-1]), raw(combined[:, :-1])), "prefix changed")
        for left, right in [(base, combined), (off, on)]:
            require(torch.equal(raw(left), raw(right)) == (expected == 0), "wrong effect")
        diff = (combined.float() - base.float())[0, -1]
        j = int(diff.abs().argmax())
        return dict(text=text, token_ids=ids[0].tolist(), matching_heads=expected,
                    changed_coordinates=int(diff.count_nonzero()),
                    coordinate=j, original=float(base[0, -1, j]), combined=float(combined[0, -1, j]),
                    first_token_ids=[int(x[0, -1].argmax()) for x in (off, on, back)])

    with torch.inference_mode(), prepare(api, cp, bank.parent, bank.stem, sha(bank.read_bytes())) as snap:
        results = [compare("Дождь стучит по", 16, snap), compare("Кот стучит по", 0, snap)]
    check_parameters()
    print(json.dumps(dict(parameters=sum(p.numel() for p in parameters.values()),
                          parameter_tensors=len(parameters), unchanged=True, results=results),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
