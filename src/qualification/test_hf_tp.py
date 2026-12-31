# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""A stock torchrun application for synthetic Qwen4Exp/Moe TP qualification.

First run control, then attached against the same checkpoint and scratch folder.
Use a private, disposable catalog with A/B (+/- 0.25 for [6,7,8], 16 heads),
a pinned default A, and live as a mutable copy of A. No DPA imports.
"""

import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList
from transformers.distributed import DistributedConfig


def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run(mode, model_path, work):
    rank = dist.get_rank()
    size = dist.get_world_size()
    gpu = torch.cuda.is_available()
    device = torch.device("cuda", torch.cuda.current_device()) if gpu else torch.device("cpu")
    m = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            distributed_config=DistributedConfig(tp_plan="auto", tp_size=size),
            dtype=torch.float16 if gpu else torch.float32,
            local_files_only=True,
            attn_implementation="eager",
            experts_implementation="eager",
        )
        .eval()
        .requires_grad_(False)
    )
    (layer,) = [x for x in m.modules() if type(x).__name__.endswith("TextNGramEmbedding")]
    table = layer.ngram_embedding.weight
    assert m.tp_size == size > 1 and table.placements[0].dim == 1
    shard = table.to_local()
    assert shard.shape[1] * size == 128
    initial = (m.config.to_json_string(), m.generation_config.to_json_string(), sha(shard))
    # Record the *consumer* input to the projection, after all embedding hooks.
    (ple,) = [x for x in m.modules() if getattr(x, "ple_embedding", None) is layer]
    samples = []

    def capture(module, args):
        samples.append(args[0].detach().clone())

    hook = ple.key_proj.register_forward_pre_hook(capture)
    prompt = torch.tensor([[6, 7, 8]], device=device)
    other = torch.tensor([[6, 7, 9]], device=device)

    def forward(ids, **kw):
        samples.clear()
        logits = m(ids, use_cache=False, **kw).logits
        assert logits.shape == (1, ids.shape[1], m.config.vocab_size) and bool(logits.isfinite().all())
        assert len(samples) == 1 and samples[0].shape == (1, ids.shape[1], 2048)
        return sha(logits), samples[0]

    def generate(ids, **kwargs):
        samples.clear()
        answer = m.generate(
            ids,
            max_new_tokens=3,
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
            **kwargs,
        )
        assert len(answer.logits) == len(samples) == 3
        return [sha(x) for x in answer.logits], answer.sequences.tolist()

    base = {} if mode == "control" else {"dpa_banks": []}
    first, raw = forward(prompt, **base)
    miss, _ = forward(other, **base)
    gen, seq = generate(prompt, **base)
    control = dict(full=first, miss=miss, decode=gen, sequence=seq, ple=sha(raw))
    reference = work / f"native-{rank}.json"
    result = dict(
        engine=type(m).__name__,
        rank=rank,
        world=size,
        device=str(device),
        backend=dist.get_backend(),
        hardware=torch.cuda.get_device_name(device) if gpu else "cpu",
        dtype=str(table.dtype),
        shard=list(shard.shape),
        global_shape=list(table.shape),
        local_hash=initial[2],
        native=control,
        mode=mode,
    )
    if mode == "control":
        with reference.open("x") as f:
            json.dump(control, f)
    else:
        assert mode == "attached" and control == json.loads(reference.read_text())
        a, arow = forward(prompt, dpa_banks=["A"])
        b, brow = forward(prompt, dpa_banks=["B"])
        assert len({first, a, b}) == 3
        for delta, row in ((0.25, arow), (-0.25, brow)):
            expected = raw.clone()
            pattern = torch.tensor(
                [delta if (j + h) % 3 else -delta for h in range(16) for j in range(128)], device=device
            )
            expected[0, -1] = (raw[0, -1].float() + pattern).to(raw.dtype)
            assert torch.equal(row, expected), "gathered PLE changed outside the expected correction"
        assert a == forward(prompt, dpa_banks=["A"])[0] == forward(prompt)[0]
        assert (
            first == forward(prompt, dpa_banks=["A", "B"])[0] == forward(prompt, dpa_banks=["B", "A"])[0]
        )
        assert miss == forward(other, dpa_banks=["A"])[0]
        active = generate(prompt, dpa_banks=["A"])
        assert active[0] != gen

        class Next(LogitsProcessor):
            def __init__(self, action=None):
                self.action = action

            def __call__(self, input_ids, scores):
                if input_ids.shape[1] == 2:
                    if self.action == "cancel" or (self.action == "cancel_one" and rank == 0):
                        raise InterruptedError("application cancelled")
                    if self.action == "replace" and rank == 0:
                        tmp = work / "replacement"
                        with tmp.open("xb") as f:
                            f.write((work / "B.dpa").read_bytes())
                        tmp.replace(work / "live.dpa")
                    scores.fill_(-float("inf"))
                    scores[:, 9 if self.action == "diverge" and rank == 0 else 8] = 0
                return scores

        def cached(name, action=None):
            return generate(
                prompt[:, :2], dpa_banks=[name], logits_processor=LogitsProcessorList([Next(action)])
            )

        left = cached("A")
        right = cached("B")
        assert left[0][0] == right[0][0] and left[0][1] != right[0][1]
        assert cached("live", "replace") == left and cached("live") == right
        try:
            cached("A", "cancel")
        except InterruptedError:
            pass
        else:
            raise AssertionError("lost cancellation")
        for action in ("cancel_one", "diverge"):
            try:
                cached("A", action)
            except InterruptedError:
                assert rank == 0 and action == "cancel_one"
            except ValueError as exc:
                assert "DPA TP" in str(exc) and (rank != 0 or action == "diverge")
            else:
                raise AssertionError("missed asymmetric decode failure")
        assert cached("B") == right
        rejected = []
        for reason, call in [
            ("different bank", lambda: forward(prompt, dpa_banks=["A" if rank == 0 else "B"])),
            ("rank-local error", lambda: forward(prompt, dpa_banks=["A" if rank else "unknown"])),
            ("different input", lambda: forward(other if rank == 0 else prompt, dpa_banks=["A"])),
            ("path", lambda: forward(prompt, dpa_banks=["../B"])),
            ("duplicate", lambda: forward(prompt, dpa_banks=["B", "B"])),
            ("malformed", lambda: forward(prompt, dpa_banks="B")),
            ("wrong checkpoint", lambda: forward(prompt, dpa_banks=["wrong"])),
            ("damaged bank", lambda: forward(prompt, dpa_banks=["broken"])),
        ]:
            samples.clear()
            try:
                call()
            except ValueError as exc:
                assert "DPA TP" in str(exc) and not samples
                rejected.append(reason)
            else:
                raise AssertionError(reason)
        assert forward(prompt, dpa_banks=[])[0] == first and forward(prompt)[0] == a
        result.update(
            a=a,
            b=b,
            decode_a=active,
            cache_a=left,
            cache_b=right,
            rejection=rejected,
            restored=True,
            revision_pinned=True,
            cancellation=True,
            rejected_asymmetric_cancel=True,
            rejected_divergent_decode=True,
            ple_exact=True,
        )
    assert initial == (m.config.to_json_string(), m.generation_config.to_json_string(), sha(shard))
    hook.remove()
    result["unchanged"] = True
    comparable = {
        k: v for k, v in result.items() if k not in ("rank", "local_hash", "device", "hardware")
    }
    packet = torch.tensor(
        list(hashlib.sha256(json.dumps(comparable, sort_keys=True).encode()).digest()), device=device
    )
    peers = [torch.empty_like(packet) for _ in range(size)]
    dist.all_gather(peers, packet)
    assert all(torch.equal(packet, p) for p in peers)
    result["ranks_equal"] = True
    with (work / f"{mode}-{rank}.json").open("x") as f:
        json.dump(result, f, indent=2)
    print("PASS", mode, result["engine"], device, rank, size, first[:16], flush=True)


if __name__ == "__main__":
    assert len(sys.argv) == 4
    if not __debug__:
        sys.exit("assertions required")
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(seconds=120))
    try:
        with torch.no_grad():
            run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
    finally:
        dist.destroy_process_group()
