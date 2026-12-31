# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Local torchrun bridge. The application owns the process group and all model calls."""

import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from types import MethodType

from dpa_hf_serve import LIB, LIMIT, check, digest, freeze, local, prepare, verify

PINS = {
    "distributed/tensor_parallel.py": "c171517638ca398c671deb1b7d6a84529346555bf059f608e753e67611ccb395",
    "generation/utils.py": "f40b061b99ce700348172adf69e668bef6d933e2fb5ed152adf2e2b85e375ccd",
    "modeling_utils.py": "b2dcf15dc848dcd68572d74fa63634dcfbeab4772993bc63bcd7c86400f0352a",
    "models/qwen4_exp/configuration_qwen4_exp.py": "162e5680285dd07146c64cf0eea8c623e65291da26e5f18ca8943231c020d1e6",
    "models/qwen4_exp/modeling_qwen4_exp.py": "242de5e2f01d6d83065f8efd1124f12e5dff257d5c5499c29475d9075b1ab843",
    "models/qwen4_moe/configuration_qwen4_moe.py": "5d714f2a1eed524da9b0d74daf425641733fb5028efb2868760b60660fd7334a",
    "models/qwen4_moe/modeling_qwen4_moe.py": "c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164",
}
KINDS = {"Qwen4ExpForCausalLM": "qwen4_exp", "Qwen4MoeForCausalLM": "qwen4_moe"}


def requirements():
    for name in ("transformers", "accelerate", "torch", "safetensors", "tokenizers", "numpy"):
        check(importlib.util.find_spec(name) is not None, f"missing {name} in {sys.executable}")
    check(
        os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD", "1") == "1", "PyTorch backend autoload disabled"
    )
    dist = importlib.metadata.distribution("transformers")
    root = Path(dist.locate_file("transformers")).resolve()
    check(
        dist.version == "5.26.0"
        and Path(importlib.util.find_spec("transformers").origin).resolve().parent == root,
        "expected installed Transformers 5.26.0",
    )
    for name, sha in PINS.items():
        check(digest((root / name).read_bytes()) == sha, "unverified Transformers source " + name)
    return root


class Rejected(ValueError):
    """The whole TP group has already consumed the rejection packet."""


def agree(torch, operation):
    """All participants exchange a success flag and a digest, including on a local rejection."""
    dist = torch.distributed
    check(dist.is_initialized(), "initialize the application's TP group before inference")
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if "nccl" in str(dist.get_backend())
        else torch.device("cpu")
    )
    error = None
    signature = bytes(32)
    if operation is not None:
        try:
            signature = hashlib.sha256(operation()).digest()
        except Exception as exc:
            error = exc
    # PyTorch may update collective outputs outside the caller's inference context.
    with torch.inference_mode(False), torch.no_grad():
        status = torch.tensor(
            [int(operation is not None and error is None), *signature], dtype=torch.uint8, device=device
        )
        replies = [torch.empty_like(status) for _ in range(dist.get_world_size())]
        dist.all_gather(replies, status)
        packets = torch.stack(replies).cpu().tolist()
    if not all(p[0] for p in packets):
        raise Rejected("DPA TP request rejected on at least one rank") from error
    if any(p != packets[0] for p in packets):
        raise Rejected("DPA TP ranks disagree on request, checkpoint or bank revision")


def fingerprint(torch, ids):
    check(
        isinstance(ids, torch.Tensor)
        and ids.ndim == 2
        and ids.shape[0] == 1
        and ids.shape[1] > 0
        and ids.dtype in (torch.int32, torch.int64),
        "expected one unpadded token sequence",
    )
    return ids.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes()


class Binding:
    def __init__(self, torch, model, cfg):
        self.torch = torch
        self.model = model
        self.cfg = dict(cfg)
        self.ready = False
        self.first = True
        self.lock = threading.Lock()
        self.generating = None

    def setup(self):
        torch = self.torch
        model = self.model
        kind = KINDS[type(model).__name__]
        root = requirements()
        origin = Path(sys.modules[type(model).__module__].__file__).resolve()
        check(origin == root / f"models/{kind}/modeling_{kind}.py", "unexpected model origin")
        path = getattr(model.config, "_name_or_path", None) or model.name_or_path
        check(path and Path(path).is_dir(), "load local Qwen4 weights with from_pretrained")
        path = Path(path).resolve(strict=True)
        check(not self.cfg["model"] or path == Path(self.cfg["model"]), "wrong checkpoint path")
        self.adapter = local("_sekai_tp_adapter", "engine-adapters/transformers/dpa_transformers.py")
        layer = self.adapter._embedding(model)
        weight = layer.ngram_embedding.weight
        from torch.distributed.tensor import DTensor, Shard

        world = torch.distributed.get_world_size()
        check(
            world == int(os.environ["LOCAL_WORLD_SIZE"]) == model.tp_size and world > 1,
            "expected a single local tensor-parallel group",
        )
        check(
            isinstance(weight, DTensor)
            and weight.placements == (Shard(1),)
            and weight.device_mesh.ndim == 1
            and weight.device_mesh.size() == world
            and weight.device_mesh.get_local_rank() == torch.distributed.get_rank()
            and weight.shape[1] == 128
            and weight.to_local().shape[1] * world == 128,
            "expected equally split embedding_colwise PLE weights",
        )
        self.weight = weight
        self.layer = layer
        reader = local("_sekai_tp_model", "engine-adapters/transformers/dpa_hf_cli.py")
        cp = reader.Checkpoint(path, self.cfg["limit"])
        check(
            cp.kind == kind + "_text"
            and reader.read_json(reader.bounded(path / "config.json", 2 << 20)).get("model_type")
            == cp.kind,
            "expected matching text checkpoint",
        )
        self.cfg.update(identity=cp.identity, model=str(path), stamps={**cp.metadata, **cp.stamps})
        self.plugin = local("_sekai_tp_native", "plugin/dpa.py").Plugin(LIB)
        self.ready = True

    def call(self, method, fn, args, kwargs):
        torch = self.torch
        if method == "forward" and self.generating == threading.get_ident():

            def step():
                check("dpa_banks" not in kwargs, "selection cannot change during generation")
                ids = args[0] if args else kwargs.get("input_ids")
                return b"step" + fingerprint(torch, ids)

            agree(torch, step)
            return fn(*args, **kwargs)

        check(self.lock.acquire(blocking=False), "overlapping model calls on one TP group")
        try:
            with ExitStack() as stack:

                def begin():
                    if not self.ready:
                        self.setup()
                    check(self.layer.ngram_embedding.weight is self.weight, "TP weights changed")
                    check(not torch.compiler.is_compiling(), "expected eager inference")
                    check(
                        all(
                            kwargs.get(k) is None
                            for k in (
                                "inputs_embeds",
                                "seq_idx",
                                "ple_input_ids",
                                "cu_seq_lens_q",
                                "cu_seq_lens_k",
                                "assistant_model",
                                "custom_generate",
                            )
                        )
                        and (method != "forward" or len(args) < 5 or args[4] is None),
                        "unsupported alternate or packed input",
                    )
                    if method == "generate":
                        generation = args[1] if len(args) > 1 else kwargs.get("generation_config")
                        generation = (
                            generation if generation is not None else self.model.generation_config
                        )
                        for field in ("num_beams", "num_return_sequences"):
                            check(
                                kwargs.get(field, getattr(generation, field, None)) in (None, 1),
                                "expected one unexpanded text sequence",
                            )
                    check(
                        kwargs.get("cache") is None
                        and kwargs.get("past_key_values") is None
                        and (method != "forward" or len(args) < 4 or args[3] is None),
                        "start with a fresh cache and use generate for incremental decode",
                    )
                    ids = args[0] if args else kwargs.get("inputs", kwargs.get("input_ids"))
                    prompt = fingerprint(torch, ids)
                    mask = (
                        args[1]
                        if method == "forward" and len(args) > 1
                        else kwargs.get("attention_mask")
                    )
                    check(
                        mask is None or (mask.shape == ids.shape and bool((mask == 1).all())),
                        "padding unsupported",
                    )
                    body = {"dpa_banks": kwargs.pop("dpa_banks")} if "dpa_banks" in kwargs else {}
                    domain, blobs = freeze(self.cfg, self.plugin, body)
                    snap = stack.enter_context(prepare(self.cfg, self.plugin, blobs))
                    check(snap.domain == domain)
                    self.session = stack.enter_context(self.adapter.attach(self.model, snap))
                    params = [
                        kwargs.get(k)
                        for k in (
                            "max_new_tokens",
                            "max_length",
                            "num_beams",
                            "num_return_sequences",
                            "do_sample",
                            "use_cache",
                        )
                    ]
                    return (
                        json.dumps(
                            [method, self.cfg["identity"], domain, str(self.weight.dtype), params],
                            sort_keys=True,
                        ).encode()
                        + prompt
                    )

                agree(torch, begin)
                if method == "generate":
                    self.generating = threading.get_ident()
                try:
                    result = fn(*args, **kwargs)
                except Rejected:
                    raise
                except Exception:
                    # An application callback can cancel on one rank between
                    # steps. Meet its peers at their next step/finish barrier.
                    # Preserve the caller's original exception on this rank.
                    try:
                        agree(torch, None)
                    except Rejected:
                        pass
                    raise
                session = self.session

                def finish():
                    verify(self.cfg)
                    check(session.staged_tokens > 0 and not session.failed, "no verified PLE evaluation")
                    return f"done:{session.domain}:{session.staged_tokens}:{session.hits}".encode()

                agree(torch, finish)
                if torch.distributed.get_rank() == 0:
                    if self.first or self.cfg["trace"]:
                        print(
                            f"DPA evaluated: engine=transformers-tp ranks={self.model.tp_size} tokens={session.staged_tokens} hits={session.hits} domain={session.domain[:16]}",
                            file=sys.stderr,
                            flush=True,
                        )
                    if self.first:
                        Path(os.environ["DPA_CONFIRM"]).touch(exist_ok=True)
                        self.first = False
                return result
        finally:
            self.generating = None
            self.session = None
            self.lock.release()

    def wrap(self, name):
        original = getattr(self.model, name)

        @functools.wraps(original.__func__)
        def invoke(model, *args, **kwargs):
            return self.call(name, original, args, kwargs)

        setattr(self.model, name, MethodType(invoke, self.model))


def install(torch, cfg):
    # Observe only construction of the selected class. No Transformers import
    # during PyTorch initialization and no process-wide method replacements.
    def observe(model, name, child):
        cls = type(model)
        family = KINDS.get(cls.__name__)
        if (
            name != "lm_head"
            or not family
            or cls.__module__ != f"transformers.models.{family}.modeling_{family}"
        ):
            return
        if "_sekai_tp_binding" not in vars(model):
            binding = Binding(torch, model, cfg)
            binding.wrap("generate")
            binding.wrap("forward")
            model._sekai_tp_binding = binding

    return torch.nn.modules.module.register_module_module_registration_hook(observe)


if __name__ == "__main__":
    try:
        check(sys.argv[1] in ("--doctor", "--check"))
        requirements()
        local("_sekai_tp_native", "plugin/dpa.py").Plugin(LIB)
        if sys.argv[1] == "--doctor":
            print(
                json.dumps(
                    dict(
                        engine="torchrun",
                        transformers="5.26.0",
                        torch=importlib.metadata.version("torch"),
                        selection="dpa_banks",
                        max_banks=16,
                        max_mib=LIMIT >> 20,
                        check="installed files and dependency discovery",
                        python=sys.executable,
                        model_verified=False,
                        inference_tested=False,
                    ),
                    indent=2,
                )
            )
    except Exception as error:
        sys.exit("DPA: torchrun preflight failed: " + str(error))
