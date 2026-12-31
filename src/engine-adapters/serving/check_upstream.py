# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""CPU checks against pinned upstream definitions. Run in a fresh process."""
import __future__
import ast
import enum
import hashlib
import logging
import math
import struct
import sys
import tempfile
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import sympy
import torch
from torch import nn
from torch.nn import functional as F

from dpa_worker import open_worker, open_hf_worker

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "plugin"))
from dpa import Plugin
sys.path.insert(0, str(HERE.parent / "transformers"))

PINS = {
    "vllm.models.qwen4_exp.cpu.ple_layer": "4dff89d4183f33e790edede59cc78293c3337ae96838fdbf645c52b4a5925b1f",
    "vllm.models.qwen4_exp.cpu.ngram_embedding": "38f68047752829d8122f3036f976364b3231cf59c2551f470d38fb0a8cd1e8ef",
    "vllm.models.qwen4_exp.nvidia.ple_layer": "b344ea19def91955d54e43df517b605f39d5029ffb7332c43e8676699ee49bbd",
    "vllm.models.qwen4_exp.nvidia.ngram_embedding": "6360378fd24f19676b0b1cd8d0216b5843e85527de6a71e70a27bcebe679725f",
    "sglang.srt.models.qwen4_exp": "4be33da61292b23554a5e1298dadb9fea20ad4a9068c08c4d994fec806eecbe6",
}
VOCAB, EOS = 248320, 248044
CFG = NS(hidden_size=2048, hc_count=4, ple_conv_kernel_size=4, ngram_size=3,
         ple_embed_dim=2048, heads_per_ngram=8, eos_token_id=EOS, vocab_size=VOCAB,
         ngram_vocab_size_base=10_000_000, make_ngram_vocab_size_divisible_by=512,
         split_ngram_parts=128, ple_offload_embedding=False, rms_norm_eps=1e-6)


def load(root, name, definitions, **bindings):
    folder = root / "python" if name.startswith("sglang.") else root
    path = folder.joinpath(*name.split(".")).with_suffix(".py")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[name]:
        raise ValueError(f"wrong source revision: {path.name}")
    if name in sys.modules:
        raise RuntimeError("use a dedicated fresh Python process")
    source = ast.parse(data, filename=str(path))
    nodes = [node for node in source.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
             and node.name in definitions]
    if sorted(x.name for x in nodes) != sorted(definitions):
        raise AssertionError("missing upstream definitions")
    mod = ModuleType(name)
    mod.__file__ = str(path)
    mod.__dict__.update(dict(torch=torch, nn=nn, F=F, sympy=sympy, math=math,
                             logger=logging.getLogger(name), nullcontext=nullcontext))
    mod.__dict__.update(bindings)
    sys.modules[name] = mod
    tree = ast.Module(body=nodes, type_ignores=[])
    exec(compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag,
                 dont_inherit=True), vars(mod))
    return mod


class Table(nn.Module):
    """Synthetic row provider. No allocation proportional to the full vocabulary."""
    supports_prefetch = False

    def __init__(self, count, dim, **kw):
        super().__init__()
        assert count > 160_000_000 and dim == 128
        self.count = count
        self.register_buffer("weight", torch.zeros(1, dtype=kw["params_dtype"]))

    def forward(self, ids):
        assert ids.min() >= 0 and ids.max() < self.count
        self.ids = ids.clone()
        self.raw = ((ids[..., None] + torch.arange(128)) % 31).to(self.weight.dtype) / 32
        return self.raw

    def dequantize(self, values, dtype):
        return (values * 0.5).to(dtype)


class Projection(nn.Module):
    def __init__(self, n, out, **kwargs):
        super().__init__()
        assert n == 2048
        self.output_sizes = out if isinstance(out, list) else [out]

    def forward(self, x):
        self.seen = x.clone()
        return x.repeat(1, sum(self.output_sizes) // 2048), None


def cpu_gate(key, value, hidden, *params):
    # Substitute for the vLLM fused operator downstream of the measured boundary.
    gated = value.repeat(1, 4) * torch.sigmoid(key)
    return gated, gated.clone()


def fallback_ids(nvidia, *, input_ids, query_start_loc, ngram_context,
                 ngram_heads_vocab_sizes, ngram_heads_offsets, layer_multipliers,
                 eos_token_id, heads_per_ngram, output):
    # vLLM CPU ordinarily calls a registered Triton op. Reuse the reviewed
    # NVIDIA module's pure Torch implementation on the CPU.
    assert output is None
    obj = NS(ngram_heads_vocab_sizes=ngram_heads_vocab_sizes,
             ngram_heads_offsets=ngram_heads_offsets, layer_multipliers=layer_multipliers,
             eos_token_id=eos_token_id, heads_per_ngram=heads_per_ngram, ngram_size=3,
             _shift_precompute=nvidia._shift_precompute, _shift_apply=nvidia._shift_apply)
    return nvidia.compute_ngram_ids(obj, input_ids, query_start_loc, ngram_context)


def vllm(root, backend, nvidia=None):
    prefix = "vllm.models.qwen4_exp." + backend
    config = NS(model_config=NS(dtype=torch.bfloat16), cache_config=None, quant_config=None,
                num_speculative_tokens=0, scheduler_config=NS(max_num_batched_tokens=16),
                parallel_config=NS(data_parallel_rank=0), engram_config=None,
                compilation_config=NS(static_forward_context={}))
    embedding = load(
        root, prefix + ".ngram_embedding", {"Qwen4ExpNGramEmbedding"},
        get_current_vllm_config=lambda: config,
        Qwen4ExpPLEEmbeddingMethod=NS(from_quant_config=lambda *args: None),
        Qwen4ExpPLEDeviceEmbedding=Table, Qwen4ExpPLEEmbedding=Table,
        Qwen4ExpPLEPinnedHostEmbedding=type("Pinned", (), {}),
        Qwen4ExpPLEHostStagedEmbedding=type("Staged", (), {}),
        Qwen4ExpPLEDiskOffloadEmbedding=None, Qwen4ExpPLEHostMemoryEmbedding=None,
        Qwen4ExpPLENvFp4EmbeddingMethod=type("NVFP4", (), {}),
        round_up=lambda n, d: ((n + d - 1) // d) * d,
        _embedding_method=lambda *a: None,
        ple_ngram_ids=lambda **kw: fallback_ids(nvidia, **kw))
    defs = {"Qwen4ExpPLELayer"}
    if backend == "nvidia":
        defs.add("Qwen4ExpPLEGroupedNorm")
    else:
        defs.add("qwen4_exp_cpu_ple_short_conv")

    def norm(n, eps, *args):
        return NS(weight=torch.zeros(n), variance_epsilon=eps)

    mod = load(root, prefix + ".ple_layer", defs,
               get_current_vllm_config=lambda: config,
               get_forward_context=lambda: NS(attn_metadata=None,
                   no_compile_layers=config.compilation_config.static_forward_context),
               MambaBase=object, MambaPrefillCheckpointExporter=NS, MergedColumnParallelLinear=Projection,
               Qwen4ExpNGramEmbedding=embedding.Qwen4ExpNGramEmbedding, ple_gate=cpu_gate,
               GroupedGemmaRMSNorm=norm, eager_break_during_capture=lambda f: f)
    if backend == "cpu":
        class TorchProxy:
            ops = NS(vllm=NS(qwen4_exp_cpu_ple_short_conv=mod.qwen4_exp_cpu_ple_short_conv))

            def __getattr__(self, attr):
                return getattr(torch, attr)
        mod.torch = TorchProxy()
    layer = mod.Qwen4ExpPLELayer(CFG, config, layer_idx=1, ple_dense_layer_id=0)
    return layer, embedding.Qwen4ExpNGramEmbedding


class Mode(enum.Enum):
    EXTEND = 1
    DECODE = 2
    MIXED = 3

    def is_decode(self):
        return self is Mode.DECODE

    def is_target_verify(self):
        return False

    def is_idle(self):
        return False


class State:
    """Tiny backing storage for real SGLang prepare, convolution and commit."""
    def __init__(self):
        self.history = torch.full((3, 2), EOS, dtype=torch.long)
        self.conv = torch.zeros(3, 8192, 9, dtype=torch.bfloat16)

    def get_context(self, slots):
        return self.history[slots]

    def set_context(self, slots, rows):
        self.history[slots] = rows

    def part_view(self, name):
        return self

    def wait_for_part(self, name):
        pass

    def read(self, layer, part):
        return NS(view=NS(layer_cache=lambda _: self.conv), view_layer_id=layer)


def sglang(root):
    # Disable optional hardware paths. No fused operator may execute.
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected fused kernel")

    for path, ops in (
        ("embeddings.qwen4_ngram", ["ngram_hash"]),
        ("elementwise.qwen4_gate", ["gate_value", "gate_reduce"]),
        ("mamba.qwen4_short_conv", ["short_conv_state"]),
    ):
        fq = "sglang.kernels.ops." + path
        if fq in sys.modules:
            raise RuntimeError("expected fresh interpreter")
        kernel = sys.modules[fq] = ModuleType(fq)
        for op in ops:
            setattr(kernel, "can_fuse_qwen4_" + op, lambda *args: False)
            setattr(kernel, "fused_qwen4_" + op, forbidden)
    state = State()
    pool = NS(layer_router=state)
    backend = NS(forward_state_slots=lambda n, _: NS(working=torch.arange(1, n + 1)))
    mod = load(root, "sglang.srt.models.qwen4_exp",
               {"Qwen4ExpPLELayer", "Qwen4ExpNGramEmbedding", "Qwen4ExpPLEGroupedNorm",
                "_prepare_ple_batch", "_commit_ple_batch", "_ple_track_targets",
                "_get_ple_forward_mode", "_get_processed_token_count", "_pad_token_rows",
                "_short_conv1d", "_use_qwen4_varlen_prefill"},
               _PLEBatch=NS, ForwardMode=Mode, _SHORT_CONV_MAX_NUMEL=torch.iinfo(torch.int32).max,
               ReplicatedLinear=Projection, VocabParallelEmbedding=Table, _is_npu=False,
               get_memory=lambda: NS(enable_hi_engram=False), is_cuda=lambda: False,
               _use_attn_tp_ngram=lambda: False, is_dp_attention_enabled=lambda: False,
               layernorm_sp=NS(runs_sp=lambda *a: False), _ple_table_is_fp8=lambda *a: False,
               NGRAM_PART=1, SHORT_CONV_PART=2, get_req_to_token_pool=lambda: pool,
               get_attn_backend=lambda: backend, get_token_to_kv_pool=lambda: pool)
    layer = mod.Qwen4ExpPLELayer(CFG, layer_id=1)
    layer.ple_embedding.ngram_embedding.weight_scale.fill_(0.5)
    layer.conv1d.weight.fill_(0.025)
    return layer, mod, state


class Model(nn.Module):
    def __init__(self, layer, sg=None, state=None):
        super().__init__()
        self.layer = layer
        self.sg = sg
        self.state = state
        self.history = torch.full((2, 2), EOS, dtype=torch.int32)

    def forward(self, sequences, decode):
        lengths = [len(seq) for seq in sequences]
        ids = torch.tensor(sum(sequences, []), dtype=torch.int32)
        hidden = torch.ones(len(ids), 8192, dtype=torch.bfloat16)
        if self.sg:
            f = NS(tbo_parent_token_range=None, spec_algorithm=None, spec_info=None,
                   forward_mode=Mode.DECODE if decode else Mode.EXTEND,
                   _original_forward_mode=None, global_num_token_non_padded_cpu=len(ids),
                   extend_seq_lens=torch.tensor(lengths), extend_seq_lens_cpu=lengths,
                   out_cache_loc=None, mamba_track_indices=None, mamba_track_mask=None)
            batch = self.sg._prepare_ple_batch(ids, f, ngram_size=3, ngram_eos_token_id=EOS)
            out = self.layer(hidden, f, batch)
            self.sg._commit_ple_batch(batch, f)
        else:
            offsets = torch.tensor([0] + lengths).cumsum(0, dtype=torch.int32)
            out = self.layer(hidden, ids, offsets, self.history)
        for i, seq in enumerate(sequences):
            self.history[i] = torch.tensor((self.history[i].tolist() + seq)[-2:])
        if self.sg:
            assert torch.equal(self.state.history[1:], self.history)
        return out


def fixture(folder, identity=None, name="heads", scale=1):
    values = torch.arange(1, 17, dtype=torch.float32).view(16, 1).repeat(1, 128) / 8
    manifest = {k + "_sha256": "01" * 32 for k in ("model", "tokenizer", "ple")}
    manifest.update(fingerprint=123, vocab=VOCAB, eos=EOS)
    if identity is not None:
        manifest = dict(identity)
    values *= scale
    raw = b"DPANB001" + struct.pack("<I", 1)
    raw += b"".join(bytes.fromhex(manifest[k + "_sha256"]) for k in ("model", "tokenizer", "ple"))
    raw += struct.pack("<QIIIIQ", manifest["fingerprint"], VOCAB, EOS, 16, 128, 16)
    for head, row in enumerate(values):
        raw += struct.pack("<4I", head, 8, 7, 6) + struct.pack("<f", row[0].item())[2:] * 128
    (folder / (name + ".dpa")).write_bytes(raw)
    manifest["entries"] = {name: hashlib.sha256(raw).hexdigest()}
    return manifest, values


def reject(call, part):
    try:
        call()
    except RuntimeError as error:
        assert part in str(error), error
    else:
        raise AssertionError("missing refusal: " + part)


def exercise(model, api, folder, manifest, delta, hf=None):
    model.eval()
    layer = model.layer
    name = type(layer).__module__
    table = layer.ple_embedding.ngram_embedding
    projections = [layer.key_proj, layer.value_proj] if model.sg else [layer.kv_proj]
    captured = []
    if hf is None:
        ctx = open_worker(model, api, folder, manifest, ["heads"])
    else:
        cp, banks, library = hf
        ctx = open_hf_worker(model, cp, banks, library=library)
    with ctx as worker:
        keys = [worker.cache_key] * 2
        with ThreadPoolExecutor(max_workers=1) as pool:
            reject(lambda: pool.submit(worker, cache_keys=keys).result(), "creating thread")

        # Only row 2 matches in prefill. Decode must recover [6, 7] on slot 2.
        for seqs, decode, matches in (
            ([[6, 7, 8, EOS, 8], [6, 7]], False, [2]),
            ([[8], [8]], True, [1]),
            ([[8], [8]], True, []),
        ):
            out, stats = worker(seqs, decode, cache_keys=keys)
            assert out.isfinite().all() and out.shape == (sum(map(len, seqs)), 8192)
            assert stats.requests == 2 and stats.hits == 16 * len(matches)
            expected = table.raw.float().mul(0.5)
            for row in matches:
                expected[row] += delta
            expected = expected.to(torch.bfloat16).flatten(1)
            for projection in projections:
                assert torch.equal(projection.seen, expected), name
            captured.append(table.ids.clone())
            assert not layer._forward_hooks and not layer._forward_pre_hooks
            assert all(not obj._forward_pre_hooks for obj in projections)
        if model.sg:
            assert model.state.conv.count_nonzero() > 0
        reject(lambda: worker(seqs, decode, cache_keys=["wrong"] * 2), "domain mismatch")
        reject(lambda: worker(seqs, decode, cache_keys=keys), "failed worker")
    reject(lambda: worker(seqs, decode, cache_keys=keys), "closed")
    reject(lambda: worker.cache_key, "closed")
    print("PASS", name, "source guard, real constructors and forward, 16/16/0 hits")
    return torch.cat(captured)


def hf_fixture(folder, library):
    import json
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from dpa_hf import inspect_checkpoint

    # Identity-only fixture. No claim that the small tensor can load a model.
    config = dict(vars(CFG), model_type="qwen4_moe_text", ple_layer_ids=[2],
                  max_position_embeddings=512)
    (folder / "config.json").write_text(json.dumps(config))
    Tokenizer(WordLevel({str(i): i for i in range(EOS + 1)})).save(str(folder / "tokenizer.json"))
    save_file({"model.layers.1.ple.ple_embedding.ngram_embedding.weight": torch.zeros(4, 128)},
              folder / "model.safetensors")
    cp = inspect_checkpoint(folder)
    banks = {}
    for name, scale in (("one", 0.25), ("two", 0.75)):
        manifest, _ = fixture(folder, cp.identity, name, scale)
        banks[folder / (name + ".dpa")] = manifest["entries"][name]
    return cp, banks, library


def check_hf(model, hf):
    cp, banks, library = hf

    def domain(selection):
        with open_hf_worker(model, cp, selection, library=library) as worker:
            return worker.cache_key

    assert domain(banks) == domain(dict(reversed(list(banks.items()))))
    assert domain(banks) != domain(list(banks)[:1])
    first = next(iter(banks))
    for invalid in ({first: "ff" * 32}, [first, first], [first.parent / "heads.dpa"]):
        try:
            domain(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("unexpected acceptance of digest/duplicate/identity mismatch")
    print("PASS DPA-HF-v1 inspection, two-bank order, isolation and invalid inputs")


@torch.inference_mode()
def main(root, library):
    api = Plugin(library)
    nv, nv_embedding = vllm(root, "nvidia")
    cpu, _ = vllm(root, "cpu", nv_embedding)
    sg = sglang(root)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        folder = Path(tmp)
        manifest, delta = fixture(folder)
        ids = [exercise(m, api, folder, manifest, delta)
               for m in (Model(nv), Model(cpu), Model(*sg))]
        assert all(torch.equal(ids[0], other) for other in ids[1:])
        print("PASS packed ID agreement", tuple(ids[0].shape), "SGLang history and convolution")
        # The shared HF loader uses a temporary directory for authenticated bank bytes.
        old_tmp = tempfile.tempdir
        try:
            tempfile.tempdir = str(folder)
            hf = hf_fixture(folder, library)
            check_hf(Model(nv).eval(), hf)
            sg[2].history.fill_(EOS)
            sg[2].conv.zero_()
            for model in (Model(nv), Model(cpu), Model(*sg)):
                ids_hf = exercise(model, api, folder, manifest, delta, hf)
                assert torch.equal(ids_hf, ids[0])
            print("PASS two overlapping banks compose at all three projection boundaries")
        finally:
            tempfile.tempdir = old_tmp


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit("python -B check_upstream.py SOURCE_ROOT LIBDPA_SO (assertions required)")
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
