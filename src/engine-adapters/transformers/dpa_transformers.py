# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Eager, one sequence, one process, one immutable DPA selection per session."""
import threading
import torch
import torch.nn.functional as F


def _check(value, reason):
    if not value:
        raise ValueError(reason)


def _embedding(model):
    kind = type(model).__name__
    names = {"Qwen4MoeForCausalLM": "Qwen4MoeTextNGramEmbedding",
             "Qwen4ExpForCausalLM": "Qwen4ExpTextNGramEmbedding"}
    _check(kind in names and type(model).__module__.startswith("transformers.models.qwen4"),
           "expected a Transformers Qwen4Moe/Exp causal LM")
    layers = [x for x in model.modules() if type(x).__name__ == names[kind]]
    _check(len(layers) == len(model.config.ple_layer_ids) == 1, "one PLE layer required")
    x = layers[0]
    _check((x.ngram_size, x.heads_per_ngram, x.ngram_heads, x.context_len,
            x.ple_layer_index, x.ngram_embedding.embedding_dim) == (3, 8, 16, 2, 0, 128),
           "unsupported Qwen4 PLE geometry")
    _check(model.config.ple_layer_ids == [x.layer_idx + 1] and
           model.config.vocab_size == x.unigram_vocab_size, "inconsistent PLE config")
    _check(not model.training and not model.is_activation_checkpointing, "use eager eval mode")
    return x


def _cache_guard(module, args, kwargs):
    # Also protect a detached host from caches produced while an adapter was active.
    cache = kwargs.get("cache")
    if cache is None:
        cache = kwargs.get("past_key_values", args[3] if len(args) > 3 else None)
    owner = getattr(cache, "_dpa_v1_session", None)
    current = getattr(module, "_dpa_v1_active", None)
    if owner is not None and (current is None or owner is not current.tag):
        raise ValueError("cache belongs to another DPA session; start a fresh cache")
    if current is None:
        return
    _check(not current.failed, "discard failed DPA session and cache")
    _check(threading.get_ident() == current.thread, "one host thread per DPA session")
    _check(not module.training and not torch.compiler.is_compiling(), "eager eval mode required")
    ids = kwargs.get("input_ids", args[0] if args else None)
    _check(ids is not None and ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] > 0,
           "one nonempty text sequence required")
    _check(all(kwargs.get(k) is None for k in ("seq_idx", "inputs_embeds", "ple_input_ids",
                                               "cu_seq_lens_q", "cu_seq_lens_k")),
           "packed or alternate embeddings unsupported")
    mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
    _check(mask is None or (isinstance(mask, torch.Tensor) and mask.ndim == 2 and bool((mask == 1).all())),
           "use a single unpadded sequence")
    if cache is not None:
        _check(current.snapshot is not None, "disable caching for positive training")
        _check(type(cache).__name__ == "DynamicCache", "only DynamicCache is supported")
        if owner is None:
            _check(cache.get_seq_length() == 0 and
                   cache.get_conv_state(current.layer.layer_idx, state_idx=2) is None,
                   "untrusted prefilled cache")


class _Session:
    def __init__(self, model, snapshot=None, keys=None):
        self.model = model
        self.layer = _embedding(model)
        self.snapshot = snapshot
        self.tag = object()
        self.hits = self.staged_tokens = 0
        self.handles = []
        self.pending = None
        self.failed = False
        self.closed = False
        self.eos, self.vocab = self.layer.eos_token_id, self.layer.unigram_vocab_size
        if snapshot is not None:
            _check((snapshot.eos, snapshot.vocab) == (self.eos, self.vocab),
                   "bank vocab or EOS differs from model")
            self.domain = snapshot.domain
            self.values = torch.frombuffer(bytearray(snapshot.values()), dtype=torch.float32).view(-1, 128)
            _check(not bool(self.values[0].any()), "invalid zero sentinel")
        else:
            _check(not any(p.requires_grad for p in model.parameters()), "freeze all model weights first")
            self.keys = tuple(keys)
            for k in self.keys:
                _check(isinstance(k, tuple) and len(k) == 4 and type(k[0]) is int and 0 <= k[0] < 16
                       and all(type(x) is int and 0 <= x < self.vocab for x in k[1:])
                       and (k[2] != self.eos or k[3] == self.eos), "invalid DPA train key")
            self.index = {k:i for i,k in enumerate(self.keys, 1)}
            _check(len(self.keys) == len(self.index) > 0, "empty or duplicate train addresses")
            device = next(model.parameters()).device
            _check(device.type != "meta" and all(p.device == device for p in model.parameters()),
                   "training requires one resident device")
            self.delta = torch.nn.Parameter(torch.zeros(len(self.keys), 128, device=device, dtype=torch.float32))

    def __enter__(self):
        text = self.model.model
        _check(not self.closed and getattr(text, "_dpa_v1_active", None) is None, "adapter already used")
        if not hasattr(text, "_dpa_v1_guard"):
            text._dpa_v1_guard = text.register_forward_pre_hook(_cache_guard, with_kwargs=True, prepend=True)
        text._dpa_v1_active = self
        self.thread = threading.get_ident()
        try:
            self.handles.append(self.layer.register_forward_pre_hook(self._stage, with_kwargs=True))
            self.handles.append(self.layer.register_forward_hook(self._add, always_call=True))
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if getattr(self.model.model, "_dpa_v1_active", None) is self:
            del self.model.model._dpa_v1_active
        self.pending = None
        self.closed = True

    def __exit__(self, *exc):
        self.close()

    def _stage(self, module, args, kwargs):
        _check(not self.failed, "discard failed DPA session and cache")
        _check(threading.get_ident() == self.thread and self.pending is None, "concurrent DPA request")
        ids = args[0] if args else kwargs["input_ids"]
        cache = args[1] if len(args) > 1 else kwargs.get("cache", kwargs.get("past_key_values"))
        _check(ids.ndim == 2 and ids.shape[0] == 1 and kwargs.get("seq_idx") is None, "packed PLE input")
        tokens = ids[0].tolist()
        self.staged_tokens += len(tokens)
        if self.snapshot is not None:
            history = None
            if cache is not None:
                _check(type(cache).__name__ == "DynamicCache", "unsupported cache")
                owner = getattr(cache, "_dpa_v1_session", None)
                ctx = cache.get_conv_state(module.layer_idx, state_idx=2)
                _check(owner is self.tag or (owner is None and ctx is None), "incompatible cache")
                if ctx is not None:
                    _check(tuple(ctx.shape) == (1, 2), "invalid predecessor history")
                    history = tuple(reversed(ctx[0].tolist()))
                cache._dpa_v1_session = self.tag
            indices, hits, _ = self.snapshot.stage(tokens, history)
            if not hits:
                return
            indices = list(indices)
        else:
            _check(cache is None, "disable caching for positive training")
            prev = older = self.eos
            indices = []
            for token in tokens:
                indices.extend(self.index.get((h, token, prev, self.eos if prev == self.eos else older), 0)
                               for h in range(16))
                older, prev = prev, token
            hits = sum(i != 0 for i in indices)
            if not hits:
                return
        self.hits += hits
        self.pending = indices

    def _add(self, module, args, output):
        indices, self.pending = self.pending, None
        if indices is None or output is None:
            return output
        _check(output.shape == (1, len(indices)//16, 2048) and output.is_floating_point(),
               "unexpected n-gram embedding tensor")
        if self.snapshot is None:
            # Forward at the BF16 wire precision, backward through the cast.
            weights = F.pad(self.delta.bfloat16().float(), (0, 0, 1, 0))
        else:
            weights = self.values
        ix = torch.tensor(indices, dtype=torch.long, device=weights.device)
        extra = weights.index_select(0, ix).view_as(output).to(output.device)
        corrected = (output.float() + extra).to(output.dtype)
        # A finite FP32 sum can overflow at the destination precision. The
        # preceding layers may already have touched recurrent state.
        if not bool(torch.isfinite(corrected.detach()).all()):
            self.failed = True
            raise ValueError("nonfinite corrected PLE, discard session and cache")
        if self.snapshot is not None:
            # A sparse hit must preserve signed zero even within its active head.
            return torch.where(extra == 0, output, corrected)
        # Trainable zeros on selected heads still need a gradient at the origin.
        active=ix.ne(0).view(*output.shape[:-1],16,1).to(output.device)
        return torch.where(active,corrected.view(*active.shape[:-1],128),
                           output.view(*active.shape[:-1],128)).reshape_as(output)

    def export(self, verified_identity, *, public_vocab):
        """Encode nonzero BF16 rows using the trusted host identity. No filesystem writes."""
        import bank_wire as wire

        _check(self.snapshot is None, "trainable session required")
        source = verified_identity
        def digest(name):
            value = source[name + "_sha256"]
            _check(type(value) is str and len(value) == 64 and
                   all(x in "0123456789abcdef" for x in value), "invalid identity digest")
            return bytes.fromhex(value)

        _check(all(type(source[k]) is int for k in ("vocab", "eos", "fingerprint")) and
               (source["vocab"], source["eos"]) == (self.vocab, self.eos),
               "verified identity differs from model geometry")
        _check(type(public_vocab) is int and self.eos < public_vocab <= self.vocab,
               "invalid public vocabulary")
        identity = wire.Identity(digest("model"), digest("tokenizer"), digest("ple"),
                                 source["fingerprint"], self.vocab, self.eos, 16, 128)
        _check(self.delta.shape == (len(self.keys), 128) and self.delta.dtype == torch.float32,
               "unexpected trainable tensor")
        data = wire.encode_bf16(self.delta.detach().cpu().numpy())
        rows = {}
        for key, row in zip(self.keys, data):
            _check(max(key[1:]) < public_vocab, "token outside public vocabulary")
            if (row & 0x7fff).any():
                rows[key] = row.tobytes()
        _check(rows, "no active BF16 rows")
        raw = wire.encode(identity, rows)
        wire.parse(raw, identity, wire.digest(raw))
        return raw

    def positive_loss(self, token_ids, start):
        """One accepted continuation, no labels for the prompt and no alternative targets."""
        _check(self.snapshot is None and getattr(self.model.model, "_dpa_v1_active", None) is self,
               "active trainable context required")
        _check(type(start) is int and 1 <= start < len(token_ids) and
               all(type(x) is int and 0 <= x < self.vocab for x in token_ids), "invalid positive span")
        ids = torch.tensor([token_ids], device=self.delta.device, dtype=torch.long)
        scores = self.model(ids[:, :-1], use_cache=False).logits[:, start-1:].float()
        nll = F.cross_entropy(scores[0], ids[0, start:])
        _check(bool(torch.isfinite(nll)), "nonfinite positive NLL")
        return nll


def attach(model, snapshot):
    """The caller supplies an authenticated snapshot covering the model and tokenizer."""
    return _Session(model, snapshot=snapshot)


def trainable(model, keys):
    """keys are (head, current token, previous token, older token), in optimizer order."""
    return _Session(model, keys=keys)


@torch.no_grad()
def tokenwise(model, input_ids):
    """Fresh-sequence reference scorer. Yields one vocabulary vector per token."""
    _check(input_ids.ndim == 2 and input_ids.shape[0] == 1 and input_ids.shape[1] > 0,
           "one nonempty sequence required")
    cache = None
    for token in input_ids.split(1, dim=1):
        result = model(token, cache=cache, use_cache=True)
        cache = result.cache
        _check(cache is not None, "cache required for incremental decode")
        yield result.logits
