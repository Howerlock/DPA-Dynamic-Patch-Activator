# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Opt-in Qwen4-35B-A3B PLE hooks, scoped to one eager worker forward."""
import hashlib
import importlib.util
import inspect
import threading
import weakref
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch


# Exact source compatibility pins (Git blob IDs, not security attestations).
_SGL = 'sglang.srt.models.qwen4_exp'
_SGL_101 = '914e31df4d39210064d3968eb83e77200f136958'
_PINS = {
    'vllm.models.qwen4_exp.cpu.ple_layer': (
        '4b1cbcee1b13c714ad02295e480832e2b4a2e08c',
        '3ed896b6cd1749f8411b6be9a1c4fc847d8a2707'),
    'vllm.models.qwen4_exp.nvidia.ple_layer': (
        'a6898dc2066f61f8c47a50d96ed0307efd22d2ad',
        '3f8ede834ffdb594946f64afa21c3147d347b141'),
    _SGL: ('95d16fee0bb646161f05d2d8549f3dec54dd0869',) * 2,
}
_BUSY = weakref.WeakSet()
_OWNERS = weakref.WeakKeyDictionary()
_QUARANTINE = weakref.WeakSet()
_LOCK = threading.Lock()


def _require(condition, message):
    if not condition:
        raise RuntimeError('DPA serving: ' + message)


def _source(path, expected):
    data = Path(path).read_bytes()
    header = f'blob {len(data)}\0'.encode()
    actual = hashlib.sha1(header + data, usedforsecurity=False).hexdigest()
    _require(actual == expected, f'unreviewed source {path} (blob {actual})')


def _embedding_module(name):
    return name if name == _SGL else name.rsplit('.', 1)[0] + '.ngram_embedding'


def inspect_installation():
    """Report source eligibility only, without importing either engine."""
    results = {}
    for name, pins in _PINS.items():
        try:
            spec = importlib.util.find_spec(name.split('.')[0])
            roots = list(spec.submodule_search_locations or []) if spec else []
            _require(len(roots) == 1, 'missing package or ambiguous paths')
            for module, pin in zip((name, _embedding_module(name)), pins):
                path = Path(roots[0], *module.split('.')[1:]).with_suffix('.py')
                _source(path, pin)
            results[name] = 'source match only'
        except (OSError, RuntimeError, ValueError) as error:
            results[name] = str(error)
    return results


def _identify(layer, *, sglang_server=False):
    name = type(layer).__module__
    _require(name in _PINS, 'unsupported engine module')
    pins = _PINS[name]
    if sglang_server:
        _require(name == _SGL, 'expected SGLang PLE')
        pins = (_SGL_101,) * 2
    for obj, module, cls, pin in zip(
        (layer, layer.ple_embedding), (name, _embedding_module(name)),
        ('Qwen4ExpPLELayer', 'Qwen4ExpNGramEmbedding'), pins
    ):
        _require(isinstance(obj, torch.nn.Module) and type(obj).__module__ == module
                 and type(obj).__name__ == cls and 'forward' not in vars(obj),
                 'unexpected layer type or wrapped forward')
        _source(inspect.getsourcefile(type(obj)), pin)
    _require(layer.ple_embedding.unigram_vocab_size == 248320,
             'unexpected Qwen4-35B token vocabulary')
    names = (('self', 'hidden_states', 'forward_batch', 'batch') if name == _SGL else
             ('self', 'hidden_states', 'input_ids', 'query_start_loc', 'ngram_context'))
    _require(tuple(inspect.signature(type(layer).forward).parameters) == names,
             'unexpected PLE forward signature')
    return name


def _ints(tensor, shape):
    _require(isinstance(tensor, torch.Tensor) and tensor.dtype in (torch.int32, torch.int64)
             and tensor.shape == shape, f'expected integer metadata {shape}')
    return tensor.detach().cpu().tolist()


def _vllm_chunks(args, active=None):
    hidden, tokens, offsets, history = args
    n = hidden.shape[0]
    if isinstance(tokens, torch.Tensor) and tokens.shape == (n, 1):
        tokens = tokens.reshape(-1)
    t = _ints(tokens, (n,))
    if active is not None:
        # vLLM 0.36 keeps full-capacity metadata even in eager mode. Only
        # trailing zero-length entries represent unused request slots.
        _require(offsets.ndim == 1 and history.ndim == 2 and
                 offsets.numel() == history.shape[0]+1 and 0 < active <= history.shape[0]
                 and bool((offsets[active:] == n).all()), 'invalid packed request boundaries')
        offsets, history = offsets[:active+1], history[:active]
    q = _ints(offsets, (offsets.numel(),))
    _require(len(q) >= 2 and q[0] == 0 and q[-1] == n
             and all(a < b for a, b in zip(q, q[1:])), 'empty or padded vLLM rows')
    histories = _ints(history, (len(q) - 1, 2))
    return [(t[a:b], (prev, older))
            for a, b, (older, prev) in zip(q, q[1:], histories)]


def _sglang_chunks(args, eos, request_rows=None):
    hidden, forward, batch = args
    modes = ('EXTEND', 'DECODE') if request_rows is None else ('EXTEND', 'DECODE', 'MIXED')
    _require(forward.spec_info is None and batch.mode.name in modes
             and batch.ngram_eos_token_id == eos, 'unsupported SGLang mode or EOS')
    spec = getattr(forward, 'spec_algorithm', None)
    _require(spec is None or getattr(spec, 'name', None) == 'NONE',
             'speculative algorithm unsupported')
    _require(getattr(forward, 'tbo_parent_token_range', None) is None, 'two-batch overlap')
    if request_rows is None:
        _require(getattr(forward, 'mamba_track_indices', None) is None
                 and getattr(forward, 'mamba_track_mask', None) is None
                 and batch.use_decode_fast_path == (batch.mode.name == 'DECODE'),
                 'prefix tracking or inconsistent mode')
    else:
        # The live runner owns the additional RadixCache snapshot slots.
        # Read only the working rows and validate their exact request order.
        count = len(request_rows)
        _require(count and len(set(request_rows)) == count and min(request_rows) > 0
                 and _ints(forward.req_pool_indices, (count,)) == list(request_rows)
                 and (not batch.use_decode_fast_path or batch.mode.name == 'DECODE'),
                 'SGLang scheduler row mismatch')
    n = batch.processed_tokens
    _require(0 < n == batch.physical_tokens == hidden.shape[0], 'padded SGLang rows')
    count = batch.lengths.numel()
    lengths = _ints(batch.lengths, (count,))
    slots = _ints(batch.state_indices, (count,))
    _require(count > 0 and len(set(slots)) == count and min(slots) > 0,
             'invalid or duplicate SGLang state slot')
    width = batch.tokens_per_seq
    _require(sum(lengths) == n and min(lengths) > 0 and max(lengths) <= width
             and (batch.mode.name != 'DECODE' or width == 1), 'invalid row lengths')
    if batch.mode.name in ('EXTEND', 'MIXED'):
        offsets = [0]
        for k in lengths:
            offsets.append(offsets[-1]+k)
        _require(_ints(batch.query_start_loc, (count + 1,)) == offsets,
                 'invalid SGLang prefill offsets')
    else:
        _require(batch.query_start_loc is None, 'unexpected decode offsets')
    for mask, size in ((batch.valid_tokens, n), (batch.valid_rows, count)):
        _require(mask.shape == (size,) and mask.dtype == torch.bool and mask.all().item(),
                 'inactive SGLang row')
    _require(_ints(batch.req_indices, (n,)) == [i for i, k in enumerate(lengths) for _ in range(k)]
             and _ints(batch.token_offsets, (n,)) == [j for k in lengths for j in range(k)],
             'non-contiguous SGLang layout')
    # Avoid copying the potentially large rectangular padding to the host.
    context = batch.ngram_context
    _require(isinstance(context, torch.Tensor) and context.shape == (count, width + 2),
             'unexpected SGLang context shape')
    history = _ints(context[:, :2], (count, 2))
    tokens = _ints(context[batch.req_indices, batch.token_offsets + 2], (n,))
    chunks = []
    offset = 0
    for k, (older, prev) in zip(lengths, history):
        chunks.append((tokens[offset:offset + k], (prev, older)))
        offset += k
    return chunks, tuple(slots)


@dataclass
class Step:
    tokens: int = 0
    hits: int = 0
    requests: int = 0


class ServingOverlay:
    """One authenticated layer, one externally retained dpa.Snapshot."""

    def __init__(self, layer, snapshot, *, vocab, _sglang_server=False):
        name = _identify(layer, sglang_server=_sglang_server)
        self._sglang_server = _sglang_server
        emb = layer.ple_embedding
        self._sg = name == _SGL
        self._cpu = '.cpu.' in name
        _require((layer.hidden_size, layer.hc_count, layer.conv_kernel_size) == (2048, 4, 4)
                 and (emb.ngram_size, emb.heads_per_ngram, emb.ngram_heads) == (3, 8, 16)
                 and emb.unigram_vocab_size == vocab and 0 <= snapshot.eos < vocab,
                 'unexpected Qwen4 PLE geometry or vocabulary')
        if self._sg:
            _require(layer.layer_id == 1 and emb.ple_layer_index == 0
                     and not emb.gather_dp_tokens and emb.ngram_embed_dim == 2048
                     and emb.config.eos_token_id == snapshot.eos, 'unsupported SGLang PLE')
            self._projections = (layer.key_proj, layer.value_proj)
        else:
            _require(layer.layer_idx == 1 and layer.ple_dense_layer_id == 0
                     and emb.embedding_dim == 2048 and emb.head_dim == 128
                     and emb.eos_token_id == snapshot.eos
                     and not layer.num_spec_tokens and not getattr(layer, 'use_sequence_parallel', False),
                     'unsupported vLLM PLE, speculation or sequence parallelism')
            self._projections = (layer.kv_proj,)
        _require(len(set(self._projections)) == len(self._projections)
                 and all(isinstance(p, torch.nn.Module) for p in self._projections),
                 'unexpected projections')
        self._layer = layer
        self._signature = inspect.signature(layer.forward)
        self._token = object()
        self._snapshot = snapshot
        self._rows = torch.frombuffer(bytearray(snapshot.values()), dtype=torch.float32).view(-1, 128)
        _require(self._rows.shape[0] and not self._rows[0].count_nonzero().item()
                 and torch.isfinite(self._rows).all().item(), 'invalid DPA row table')
        self._cache_key = ('dpa-v1-preproj-fp32', name, snapshot.domain)

    def _claim(self):
        with _LOCK:
            _require(self._layer not in _QUARANTINE, 'PLE layer quarantined after cleanup failure')
            _require(self._layer not in _BUSY and self._layer not in _OWNERS,
                     'PLE layer already bound')
            _OWNERS[self._layer] = self._token

    def _quarantine(self):
        with _LOCK:
            _QUARANTINE.add(self._layer)

    def _release(self):
        with _LOCK:
            _require(self._layer not in _BUSY and _OWNERS.get(self._layer) is self._token,
                     'unowned or active PLE layer')
            del _OWNERS[self._layer]

    @property
    def cache_key(self):
        return self._cache_key

    @contextmanager
    def step(self, *, cache_keys, _observe=None, _policy=None, _entered=None, _packed=None, _request_rows=None):
        """Enclose exactly one eager model call with one cache key per request."""
        keys = tuple(cache_keys)
        layer = self._layer
        _require((_request_rows is not None) == self._sglang_server and
                 (not self._sglang_server or (_packed is not None and len(_request_rows) == len(keys))),
                 'missing or unexpected SGLang schedule')
        if _packed is None:
            _require(keys and all(key == self.cache_key for key in keys), 'cache domain mismatch')
        else:
            _require((not self._sg or self._sglang_server) and not self._cpu and keys and len(keys)==len(_packed)
                     and all(s._layer is layer and s._sglang_server == self._sglang_server and k == s.cache_key
                             for k,s in zip(keys,_packed)), 'packed cache domain mismatch')
        _require(not layer.training and not torch.is_grad_enabled(), 'inference mode required')
        _require(not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1,
                 'distributed execution unsupported')
        owner = threading.get_ident()
        result = Step()
        indices = base = corrected = None
        seen = 0
        complete = False

        def stage(_, args, kwargs):
            nonlocal indices
            _require(threading.get_ident() == owner and indices is None,
                     'concurrent or repeated PLE invocation')
            if kwargs:
                args = self._signature.bind(*args, **kwargs).args
            hidden = args[0]
            _require(not torch.compiler.is_compiling(), 'compiled execution unsupported')
            if hidden.is_cuda:
                with torch.cuda.device(hidden.device):
                    _require(not self._cpu and not torch.cuda.is_current_stream_capturing(),
                             'CUDA graph capture unsupported')
            else:
                _require(hidden.device.type == 'cpu', 'unsupported device')
            chunks, slots = (_sglang_chunks(args, self._snapshot.eos, _request_rows) if self._sg
                             else (_vllm_chunks(args, len(keys) if _packed is not None else None), None))
            _require(len(chunks) == len(keys), 'cache key count mismatch')
            if _observe is not None:
                _observe(chunks, slots)
            result.requests = len(chunks)
            staged = []
            for i, (tokens, history) in enumerate(chunks):
                source = self if _packed is None else _packed[i]
                ids, hits, _ = source._snapshot.stage(tokens, history)
                if hits:
                    ix = torch.frombuffer(ids, dtype=torch.uint32).long()
                    pos = ix.nonzero(as_tuple=True)[0]
                    staged.append((pos + result.tokens*16, source._rows.index_select(0, ix[pos])))
                result.hits += hits
                result.tokens += len(tokens)
            _require(result.tokens > 0 and result.tokens == hidden.shape[0], 'unexpected token count')
            indices = staged

        def project(module, args):
            nonlocal base, corrected, seen
            _require(threading.get_ident() == owner and indices is not None
                     and seen < len(self._projections) and module is self._projections[seen]
                     and len(args) == 1, 'projection call order mismatch')
            x = args[0]
            _require(x.shape == (result.tokens, 2048)
                     and x.dtype in (torch.float32, torch.bfloat16, torch.float16),
                     'expected unpacked floating-point PLE rows')
            _require(_policy is None or _policy == (x.device, x.dtype),
                     'projection device or dtype changed')
            if seen == 0:
                base = corrected = x
                if result.hits:
                    # Only modify matched heads. Preserve signed zero and miss bits.
                    pos = torch.cat([p for p, _ in indices]).to(x.device)
                    rows = torch.cat([r for _, r in indices]).to(x.device)
                    output = x.contiguous().view(-1, 128).clone()
                    original = output.index_select(0, pos)
                    update = (original.float() + rows).to(x.dtype)
                    rounded = torch.where(rows == 0, original, update)
                    _require(torch.isfinite(rounded).all().item(), 'non-finite corrected PLE rows')
                    output.index_copy_(0, pos, rounded)
                    corrected = output.view_as(x)
            else:
                _require(x is base, 'key/value inputs differ')
            seen += 1
            return (corrected,)

        def finish(_, args, output):
            nonlocal complete
            _require(seen == len(self._projections), 'missing PLE projection')
            complete = True

        with _LOCK:
            _require(layer not in _QUARANTINE, 'PLE layer quarantined after cleanup failure')
            _require(layer not in _BUSY and _OWNERS.get(layer, self._token) is self._token,
                     'PLE layer already bound')
            _BUSY.add(layer)
        try:
            with ExitStack() as stack:
                if _entered is None:
                    stack.callback(layer.register_forward_pre_hook(stage, with_kwargs=True).remove)
                else:
                    # An external engine has already entered the PLE module.
                    stage(layer, *_entered)
                for proj in self._projections:
                    stack.callback(proj.register_forward_pre_hook(project).remove)
                stack.callback(layer.register_forward_hook(finish).remove)
                yield result
                _require(complete, 'worker skipped PLE (cache hit or captured graph)')
        finally:
            with _LOCK:
                _BUSY.discard(layer)


if __name__ == '__main__':
    candidates = inspect_installation()
    for name, outcome in candidates.items():
        print(name, outcome)
    raise SystemExit(0 if 'source match only' in candidates.values() else 1)
